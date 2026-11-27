import ast
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from opensv_train.__main__ import _flat_phrases, parser
from opensv_train.clean_workflow import atomic_json
from opensv_train.flat_compare import cache_valid, equal_loudness
from opensv_train.flat_runtime import check_build, clean_alias, comparison_project, copy_model, recover_aliases, sha256
from opensv_train.webui import build_argv, command_schema


def test_flat_options_shared_by_cli_and_generated_webui():
    root=parser(); schema={c['name']:c for c in command_schema(root)}
    values=dict(voice=['base','trained'],data='dataset',language='en',out='comparison',flat='C:/Flat',
                flat_library='C:/Library',flat_timeout='90',flat_seed='5489',split_run='training')
    arguments=root.parse_args(build_argv(schema['evaluate'],values))
    assert arguments.flat=='C:/Flat' and arguments.flat_library=='C:/Library'
    assert arguments.flat_timeout==90 and arguments.flat_seed==5489
    training=root.parse_args(['finetune','--voice','base','--data','dataset','--language','en','--output','new','--run','run','--clean-features','--flat'])
    assert training.flat=='auto' and training.flat_max_phrases==4


def test_unknown_build_rejected_before_native_calls(tmp_path):
    launcher=tmp_path/'synthv-flat.exe'; launcher.write_bytes(b'launcher')
    engine=bytearray(512);engine[:2]=b'MZ';struct.pack_into('<I',engine,60,128)
    engine[128:132]=b'PE\0\0';struct.pack_into('<H2xI',engine,132,0x8664,0x66e2ba12)
    (tmp_path/'synthv-studio.mz').write_bytes(engine)
    check_build(launcher)
    struct.pack_into('<I',engine,136,0x12345678);(tmp_path/'synthv-studio.mz').write_bytes(engine)
    with pytest.raises(ValueError,match='not supported'):check_build(launcher)


def test_model_copy_never_replaces_conflicting_file(tmp_path):
    source=tmp_path/'source';source.write_bytes(b'model')
    target=tmp_path/'models/acoustic/model.dnni'
    copy_model(source,target);copy_model(source,target)
    assert target.read_bytes()==b'model'
    source.write_bytes(b'other')
    with pytest.raises(ValueError,match='conflicting'):copy_model(source,target)
    assert target.read_bytes()==b'model'
    assert not list(target.parent.glob('.trainsv-*'))


def alias_fixture(tmp_path):
    directory=tmp_path/'databases'/('TrainSVCompare_'+'a'*32+'_0');directory.mkdir(parents=True)
    metadata=directory/'info.112.nofs';metadata.write_text('{}')
    record=dict(token='a'*32,info=metadata.name,sha256=sha256(metadata),owner=11,owner_created=22,engine=33,engine_created=44)
    atomic_json(directory/'.trainsv-flat.json',record)
    return directory,metadata,record


def test_cleanup_preserves_modified_or_extra_files(tmp_path):
    directory,metadata,record=alias_fixture(tmp_path)
    with pytest.raises(ValueError,match='ownership'):clean_alias(directory,'wrong')
    metadata.write_text('changed')
    clean_alias(directory,record['token']);assert metadata.exists()
    metadata.write_text('{}');extra=directory/'user.txt';extra.write_text('keep')
    clean_alias(directory,record['token'])
    assert extra.read_text()=='keep' and not metadata.exists()
    with pytest.raises(ValueError,match='path'):clean_alias(tmp_path,'a'*32)


def test_interrupted_alias_recovery_respects_live_process_identity(tmp_path):
    directory,metadata,record=alias_fixture(tmp_path)
    recover_aliases(tmp_path,SimpleNamespace(created=lambda pid:{11:22}.get(pid)))
    assert metadata.exists()
    recover_aliases(tmp_path,SimpleNamespace(created=lambda pid:{33:44}.get(pid)))
    assert metadata.exists()
    # A reused PID has a different creation stamp and does not own the alias.
    recover_aliases(tmp_path,SimpleNamespace(created=lambda pid:999))
    assert not directory.exists()


def test_equal_loudness_preserves_comparison_and_prevents_clipping():
    wave=np.sin(np.arange(2000)*.1).astype(np.float32)
    equal,gains=equal_loudness([wave*.1,wave*5,wave*.001])
    np.testing.assert_allclose(equal[0],equal[1],atol=2e-7)
    np.testing.assert_allclose(equal[0],equal[2],atol=2e-7)
    assert max(abs(x).max() for x in equal)<=.850001
    assert gains['per_clip'][0]==1


def test_saved_render_cache_checks_content_and_path_boundaries(tmp_path):
    audio=tmp_path/'phrase.wav';audio.write_bytes(b'wav')
    case=dict(artifacts={audio.name:sha256(audio)})
    assert cache_valid(tmp_path,case)
    audio.write_bytes(b'changed');assert not cache_valid(tmp_path,case)
    assert not cache_valid(tmp_path,dict(artifacts={'../outside.wav':'hash'}))


def test_project_uses_unique_aliases_and_voice_language():
    project=comparison_project([('temporary-ja',dict(language='japanese',phoneset='romaji',version='112'))],['a'])
    track=project['tracks'][0]
    assert track['mainRef']['database']['name']=='temporary-ja'
    assert track['mainRef']['database']['language']=='japanese'
    assert track['mainGroup']['notes'][0]['phonemes']=='a'
    assert track['mainRef']['groupID']==track['mainGroup']['uuid']


def test_listening_selection_covers_recordings_and_pitch_before_rendering():
    phrases=[]
    for number in range(10):
        for length in (10,30):
            phrases.append(SimpleNamespace(utterance=SimpleNamespace(speaker=None,name=str(number)),frames=length,
                frame_f0=lambda pitch=100+number*30:(np.full(8,pitch),np.ones(8,bool))))
    selected=_flat_phrases(phrases,3)
    assert len({p.utterance.name for p in selected})==3
    assert selected[0].utterance.name=='0' and selected[-1].utterance.name=='9'
    assert all(p.frames==30 for p in selected)
    assert _flat_phrases(phrases,1)[0].utterance.name in ('4','5')


def test_gui_process_helper_does_not_require_torch(tmp_path):
    import sys
    code='import sys;sys.path.insert(0,'+repr(str(Path.cwd()))+');import opensv_train.windows_process;assert "torch" not in sys.modules'
    subprocess.run([sys.executable,'-I','-S','-c',code],check=True,capture_output=True)


@pytest.mark.skipif(not shutil.which('node'),reason='Node is used only for GUI command-builder checks')
def test_gui_emits_direct_and_after_training_commands(tmp_path):
    source=Path('trainsvgui_v1.4.py').read_text(encoding='utf-8');tree=ast.parse(source)
    page=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PAGE' for t in n.targets))
    script=re.search(r'<script>(.*?)</script>',page,re.S)[1]
    javascript=tmp_path/'page.js';javascript.write_text(script,encoding='utf-8')
    subprocess.run(['node','--check',str(javascript)],check=True,capture_output=True)
    builder=script[script.index('const B={'):script.index('const gb=')]
    numeric_validator=script[script.index('function addOpt('):script.index('/* ---------- refresh run buttons')]
    harness=r'''
const assert=require('node:assert/strict');
const ENV={platform:'Windows',modules:{frida:true}};
const values={voice:'base.nofs',dataset:'data',t_output:'new.nofs',v_name:'New',t_run:'run',t_steps:'12000',t_params:'all',t_modweight:'1',e_new:'new.nofs',e_out:'comparison',e_max:'3',flat_path:'C:/Flat',flat_library:'C:/Library'};
const checks={m_acoustic:true,t_featurelevel:true,t_flatafter:true,e_flat:true};
const val=id=>values[id]||'',chk=id=>!!checks[id],lang=()=> 'en';
const MODELS=['acoustic','duration','pitch','vocoder'],PRAAT_ARGS=['--praat'];
const dsNeed=()=>{},devNeed=()=>{},trainedModels=()=>['acoustic'];
'''+numeric_validator+builder+r'''
let job=B.finetune();assert.deepEqual(job.p,[]);assert(job.args.includes('--flat'));assert(job.args.includes('--flat-out'));assert(job.args.includes('--flat-max-phrases'));
assert.equal(job.args[job.args.indexOf('--modulation-weight')+1],'1');
for(const path of [String.raw`C:\path\to\captures`,String.raw`C:\path with spaces\saved features`]){
  values.t_capturecache=path;job=B.finetune();assert.deepEqual(job.p,[]);assert.equal(job.args[job.args.indexOf('--capture-cache')+1],path);
}
values.t_capturecache='';assert(!B.finetune().args.includes('--capture-cache'));
values.t_captureiterations='invalid';assert(B.finetune().p.some(p=>p.includes('capture-iterations')&&p.includes('must be a number')));values.t_captureiterations='150';
values.t_capturelr='invalid';assert(B.finetune().p.some(p=>p.includes('capture-lr')&&p.includes('must be a number')));values.t_capturelr='0.01';
checks.t_detail=true;checks.t_adversarial=true;job=B.finetune();assert.deepEqual(job.p,[]);assert(job.args.includes('--spectral-detail'));assert(!job.args.includes('--adversarial'));assert(!job.args.includes('--modulation-weight'));
checks.t_detail=false;checks.t_adversarial=false;
checks.t_twopass=true;values.t_detailsteps='400';values.t_detaillr='2e-5';values.t_detailbatch='2';job=B.finetune();assert.deepEqual(job.p,[]);assert(job.args.includes('--two-pass'));assert.equal(job.args[job.args.indexOf('--detail-steps')+1],'400');assert(!job.args.includes('--modulation-weight'));
checks.m_duration=true;checks.m_pitch=true;job=B.finetune();assert.deepEqual(job.p,[]);assert.equal(job.args[job.args.indexOf('--models')+1],'acoustic,duration,pitch');
checks.m_vocoder=true;assert(B.finetune().p.length);checks.m_vocoder=false;
checks.t_twopass=false;checks.t_detail=true;assert(B.finetune().p.length);checks.t_detail=false;checks.t_twopass=true;checks.m_duration=false;checks.m_pitch=false;
values.t_detailsteps='bad';assert(B.finetune().p.some(p=>p.includes('detail-steps')&&p.includes('number')));values.t_detailsteps='400';
values.t_seconds='60';assert(B.finetune().p.some(p=>p.includes('step counts')));values.t_seconds='';
checks.t_twopass=false;
checks.t_captureonly=true;assert(!B.finetune().args.includes('--flat'));checks.t_captureonly=false;
job=B.evaluate();assert.deepEqual(job.p,[]);assert(job.args.includes('--flat'));assert(job.args.includes('--split-run'));assert(job.args.includes('--flat-library'));
ENV.modules.frida=false;assert(B.evaluate().p.length);ENV.modules.frida=true;
checks.e_flat=false;assert(!B.evaluate().args.includes('--flat'));
values.t_capturecache=String.raw`C:\path\to\captures`;
console.log(JSON.stringify(B.finetune().args));
'''
    javascript=tmp_path/'check.cjs';javascript.write_text(harness,encoding='utf-8')
    result=subprocess.run(['node',str(javascript)],check=True,capture_output=True,text=True)
    arguments=parser().parse_args(['finetune',*json.loads(result.stdout)])
    assert arguments.capture_cache==r'C:\path\to\captures'


@pytest.mark.skipif(not shutil.which('node'),reason='Node is used only for GUI checks')
def test_two_pass_gui_preset_and_progress(tmp_path):
    module=ast.parse(Path('trainsvgui_v1.4.py').read_text(encoding='utf-8'))
    page=next(ast.literal_eval(n.value) for n in module.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PAGE' for t in n.targets))
    script=re.search(r'<script>(.*?)</script>',page,re.S)[1]
    presets=script[script.index('  $("#cleanPreset").onclick='):script.index('  $("#flatInstall").onclick=')]
    ingest=script[script.index('const pairs=s=>'):script.index('async function poll()')]
    harness=r'''
const assert=require('node:assert/strict');const nodes={};
const document={getElementById(id){return nodes[id]||(nodes[id]={checked:false,value:''})}};
const $=selector=>document.getElementById(selector.slice(1)),$$=()=>[],persist=()=>{},refresh=()=>{},chk=id=>document.getElementById(id).checked;
$('#t_capturecache').value='old dataset captures';$('#t_resume').checked=true;
'''+presets+r'''
$('#twoPassPreset').onclick();assert($('#t_twopass').checked);assert.equal($('#t_steps').value,'2000');assert.equal($('#t_detailsteps').value,'400');assert.equal($('#t_lr').value,'5e-5');assert.equal($('#t_detaillr').value,'2e-5');assert.equal($('#t_capturecache').value,'');assert(!$('#t_resume').checked);assert(!$('#t_flatafter').checked);
$('#t_flatafter').checked=true;$('#twoPassPreset').onclick();assert($('#t_flatafter').checked);
$('#m_duration').checked=true;$('#m_pitch').checked=true;$('#twoPassPreset').onclick();assert($('#m_duration').checked);assert($('#m_pitch').checked);
$('#detailPreset').onclick();assert(!$('#t_twopass').checked);assert.equal($('#t_steps').value,'400');
let JOB={step:0,total:0,val0:null,valN:null};
'''+ingest+r'''
ingest(['Training pass 1/2: initial voice','step 100/2000 (1.2s/step): total=1']);assert.equal(JOB.pass,1);assert.equal(JOB.total,2000);
ingest(['Training pass 2/2: spectral detail']);assert.equal(JOB.pass,2);assert.equal(JOB.total,0);assert.equal(JOB.step,0);
ingest(['feature capture 3/10 (reused): three']);assert.equal(JOB.phase,'capture');assert.equal(JOB.captured,3);
ingest(['spectral feedback preparation 50/300: 1']);assert.equal(JOB.phase,'critic');assert.equal(JOB.criticStep,50);
ingest(['step 100/400 (0.2s/step): total=1','Detail candidate saved: C:/New Singer Detail/info.112.nofs']);assert.equal(JOB.total,400);assert.equal(JOB.detailSaved,'C:/New Singer Detail/info.112.nofs');
'''
    path=tmp_path/'two_pass.cjs';path.write_text(harness,encoding='utf-8')
    subprocess.run(['node',str(path)],check=True,capture_output=True)
