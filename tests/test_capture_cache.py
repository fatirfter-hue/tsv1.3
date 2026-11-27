import numpy as np
import pytest

from opensv_train.capture_cache import CaptureCache


def test_capture_cache_roundtrip_and_invalidation(tmp_path):
    cache=CaptureCache(tmp_path,dict(model='one',iterations=150))
    frames=np.ones((3,72),np.float32)
    args=((None,'001',0,3,0),np.ones(720,np.float32),np.ones(3,np.float32),np.ones(3,bool),frames)
    key=cache.key(*args)
    assert cache.load(key,3) is None
    cache.save(key,frames,dict(before=1.,after=.4))
    actual,metadata=cache.load(key,3)
    np.testing.assert_array_equal(actual,frames)
    assert metadata['metrics']['after']==.4
    assert CaptureCache(tmp_path,dict(model='two',iterations=150)).key(*args)!=key
    changed=list(args);changed[1]=args[1]*2
    assert cache.key(*changed)!=key
    changed=list(args);changed[-1]=frames*2
    assert cache.key(*changed)!=key
    with pytest.raises(ValueError):cache.load(key,4)
    assert not list(tmp_path.glob('*.tmp'))
