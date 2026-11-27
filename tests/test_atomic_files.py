import json
import os
import threading

import pytest

from opensv_train import atomic_files


def test_atomic_json_retries_reader_locks_without_losing_old_data(tmp_path,monkeypatch):
    path=tmp_path/'status.json';path.write_text('{"old":true}',encoding='utf-8')
    replace=os.replace;attempts=[]
    def locked(source,destination):
        attempts.append(1)
        if len(attempts)<3:
            assert json.loads(path.read_text(encoding='utf-8'))=={'old':True}
            raise PermissionError('temporary reader lock')
        return replace(source,destination)
    monkeypatch.setattr(atomic_files.os,'replace',locked)
    monkeypatch.setattr(atomic_files.time,'sleep',lambda _:None)
    atomic_files.atomic_json(path,{'phrase':'声 → sound'})
    assert len(attempts)==3
    assert json.loads(path.read_text(encoding='utf-8'))=={'phrase':'声 → sound'}
    assert not list(tmp_path.glob('*.tmp'))


@pytest.mark.skipif(os.name!='nt',reason='Windows delete-sharing semantics')
def test_atomic_json_survives_a_real_windows_reader(tmp_path):
    path=tmp_path/'status.json';path.write_text('{"old":true}',encoding='utf-8')
    reader=path.open('r',encoding='utf-8')
    timer=threading.Timer(.15,reader.close);timer.start()
    try:
        atomic_files.atomic_json(path,{'new':True})
        assert json.loads(path.read_text(encoding='utf-8'))=={'new':True}
    finally:
        timer.join();reader.close()
