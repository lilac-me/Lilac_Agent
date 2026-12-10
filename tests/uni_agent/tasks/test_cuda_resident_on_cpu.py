"""Boundary and retry contracts; GPU acceptance is performed separately on L20."""
import base64
import hashlib
import json
import struct

import pytest

from examples.cuda_operator import resident_sandbox as sandbox
from examples.cuda_operator import resident_worker as worker
from examples.cuda_operator.resident_pool import Pool


def evaluate_filter(code, syscall, flags=0, arch=0xC000003E):
    instructions = [struct.unpack('HBBI', code[i:i+8]) for i in range(0, len(code), 8)]
    pc, accumulator = 0, 0
    while True:
        op, yes, no, value = instructions[pc]
        pc += 1
        if op == 0x20:
            accumulator = {0: syscall, 4: arch, 16: flags}[value]
        elif op == 0x15:
            pc += yes if accumulator == value else no
        elif op == 0x35:
            pc += yes if accumulator >= value else no
        elif op == 0x45:
            pc += yes if accumulator & value else no
        elif op == 6:
            return value
        else:
            raise AssertionError(op)


def test_filter_preserves_compiler_threads_but_blocks_namespace_and_ptrace(monkeypatch):
    monkeypatch.setattr(sandbox.platform, 'machine', lambda: 'x86_64')
    code = sandbox.seccomp_filter()
    allow, denied = 0x7FFF0000, 0x00050001
    for syscall in (0, 1, 9, 16, 57, 59, 202, 257):
        assert evaluate_filter(code, syscall) == allow
    assert evaluate_filter(code, 56, 0x3D0F00) == allow
    for flag in (0x20000, 0x02000000, 0x04000000, 0x08000000, 0x10000000, 0x20000000, 0x40000000):
        assert evaluate_filter(code, 56, flag) == denied
    for syscall in (101, 165, 272, 308, 310, 311, 321):
        assert evaluate_filter(code, syscall) == denied
    assert evaluate_filter(code, 435) == 0x00050026
    assert evaluate_filter(code, 0x40000000) == denied
    assert evaluate_filter(code, 0, arch=0x40000003) == 0x80000000


def test_result_collection_rejects_symlinks_and_limits_files(tmp_path):
    output = tmp_path / 'judge_out'
    output.mkdir()
    (output / 'qualification.json').write_text('{}')
    (output / 'metrics_error.log').write_text('x' * 19000)
    assert len(worker.read_outputs(tmp_path)['metrics_error.log']) == 18000
    (output / 'metrics.json').symlink_to('/etc/passwd')
    with pytest.raises(OSError):
        worker.read_outputs(tmp_path)
    (output / 'metrics.json').unlink()
    (output / 'metrics.json').write_bytes(b'x' * 256001)
    with pytest.raises(ValueError, match='Invalid verdict'):
        worker.read_outputs(tmp_path)


def test_runtime_environment_cannot_inject_credentials_or_training_paths(tmp_path):
    work, runtime = tmp_path / 'work', tmp_path / 'runtime'
    work.mkdir(); runtime.mkdir()
    with pytest.raises(ValueError, match='environment'):
        sandbox.command(work, runtime, {'ARNOLD_PASSWORD': 'test'}, seccomp_path='/filter')
    with pytest.raises(ValueError, match='environment'):
        sandbox.command(work, runtime, {'PYTHONPATH': '/training'}, seccomp_path='/filter')


def test_submit_is_idempotent_and_never_overlaps_a_slot(tmp_path, monkeypatch):
    raw = b'fixture-source'
    request = dict(uid='a'*32, candidate_sha256=hashlib.sha256(raw).hexdigest(), task_sha256='b'*64,
                   support_sha256='c'*64, op_name='Gelu', seed=42, phase='candidate')
    (tmp_path / 'requests').mkdir()
    (tmp_path / 'worker.json').write_text(json.dumps(dict(support_sha256='c'*64)))
    starts = []
    class Child:
        pid = 123
    monkeypatch.setattr(worker.subprocess, 'Popen', lambda *a, **kw: starts.append(a) or Child())
    monkeypatch.setattr(worker, 'alive', lambda _: True)
    body = dict(action='submit', request=request, archive=base64.b64encode(raw).decode())
    assert worker.rpc(tmp_path, body)['status']['phase'] == 'accepted'
    assert worker.rpc(tmp_path, body)['status']['phase'] == 'accepted'
    assert len(starts) == 1
    different = {**body, 'request': {**request, 'uid': 'd'*32}}
    assert worker.rpc(tmp_path, different)['busy'] is True
    assert len(starts) == 1
    changed = {**body, 'request': {**request, 'seed': 43}}
    with pytest.raises(ValueError, match='reused'):
        worker.rpc(tmp_path, changed)


@pytest.mark.parametrize('change', [{'uid':'../escape'}, {'op_name':'Gelu;sh'}, {'seed':-1}, {'phase':'unknown'}])
def test_invalid_request_never_reaches_execution(change):
    request = dict(uid='a'*32,candidate_sha256='b'*64,task_sha256='c'*64,support_sha256='d'*64,
                   op_name='Gelu',seed=42,phase='candidate')
    with pytest.raises(ValueError):
        worker.validate({**request, **change})


def test_pool_refuses_duplicate_pods_and_budget_overflow():
    config = dict(idc='yg', device='NVIDIA L20', root='/pool', slots=[dict(id=str(n),pod=str(n)) for n in range(5)])
    with pytest.raises(ValueError, match='four'):
        Pool(config)
    config['slots'] = [dict(id='0',pod='same'),dict(id='1',pod='same')]
    with pytest.raises(ValueError, match='own single-GPU'):
        Pool(config)
