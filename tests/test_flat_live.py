"""Opt-in real Flat/GUI cancellation and resume check, with locally supplied voices."""
import importlib.util
import json
import os
from pathlib import Path
import time

import numpy as np
import pytest
import soundfile as sf


@pytest.mark.skipif(os.name!='nt' or not os.environ.get('TRAINSV_FLAT_TEST_CONFIG'),
                    reason='Set TRAINSV_FLAT_TEST_CONFIG to a local voices/dataset configuration')
def test_gui_can_stop_and_resume_a_direct_flat_comparison(tmp_path):
    from opensv_train.windows_process import WindowsProcesses
    config=json.loads(Path(os.environ['TRAINSV_FLAT_TEST_CONFIG']).read_text(encoding='utf-8'))
    spec=importlib.util.spec_from_file_location('trainsv_gui_test',Path('trainsvgui_v1.4.py').resolve())
    gui=importlib.util.module_from_spec(spec);spec.loader.exec_module(gui)
    output=tmp_path/'comparison'
    arguments=['--data',config['dataset'],'--language',config['language'],'--out',str(output),'--max-phrases','1',
               '--device','cpu','--praat','--flat']
    for voice in config['voices']:arguments+=['--voice',voice]
    if config.get('split_run'):arguments+=['--split-run',config['split_run']]
    if config.get('flat'):arguments+=['--flat',config['flat']]
    if config.get('library'):arguments+=['--flat-library',config['library']]
    processes=WindowsProcesses();runner=gui.Runner()
    def wait_until(condition,seconds):
        deadline=time.monotonic()+seconds
        while time.monotonic()<deadline:
            if condition():return
            time.sleep(.2)
        pytest.fail('GUI Flat operation timed out:\n'+'\n'.join(runner.lines[-20:]))
    runner.start('evaluate',arguments,'Flat cancellation check')
    try:
        owned=output/'_flat_session/owned_process.json'
        wait_until(owned.exists,60)
        record=json.loads(owned.read_text(encoding='utf-8'))
        assert processes.created(record['engine'])==record['engine_created']
        runner.stop()
        wait_until(lambda:runner.status=='stopped',15)
        wait_until(lambda:processes.created(record['engine']) is None,10)
        runner.start('evaluate',arguments,'Flat resume check')
        wait_until(lambda:runner.status!='running',240)
        assert runner.status=='done','\n'.join(runner.lines[-25:])
        report=json.loads((output/'flat_comparison.json').read_text(encoding='utf-8'))
        assert report['state']=='complete' and len(report['cases'])==1
        assert report['engine']['timestamp']==0x66e2ba12
        assert all(value['audio_error_db_below_signal']>60 for value in report['cases'][0]['parity'].values())
        result=gui.list_results(str(output))
        assert result['backend']=='flat' and len(result['phrases'][0]['files'])==len(config['voices'])+2
        players=result['phrases'][0]['files'][:-1]
        waves=[sf.read(item['path'],dtype='float32')[0] for item in players]
        levels=[np.sqrt(np.mean(wave.astype(np.float64)**2)) for wave in waves]
        np.testing.assert_allclose(levels,levels[0],rtol=1e-5)
        assert max(abs(wave).max() for wave in waves)<=.850001
        # A completed comparison reuses all content-checked clips without Flat.
        token=report['engine']['base'];process_record=(output/'_flat_session/owned_process.json').read_bytes()
        runner.start('evaluate',arguments,'Flat cache check')
        wait_until(lambda:runner.status!='running',60)
        assert runner.status=='done'
        assert 'Starting a separate Flat' not in '\n'.join(runner.lines)
        assert (output/'_flat_session/owned_process.json').read_bytes()==process_record
        final=json.loads((output/'flat_comparison.json').read_text(encoding='utf-8'))
        assert final['engine']['base']==token
    finally:
        if runner.status=='running':runner.stop()
