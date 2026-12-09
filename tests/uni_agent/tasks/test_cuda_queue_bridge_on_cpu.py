import hashlib
import json
from pathlib import Path

import pytest

from examples.cuda_operator.queue_bridge import admit


def ticket(root, payload=b'candidate'):
    item = root / ('a' * 32)
    item.mkdir(parents=True)
    record = {'op_name': 'Gelu', 'candidate_sha256': hashlib.sha256(payload).hexdigest()}
    (item / 'request.json').write_text(json.dumps(record))
    return item


def test_bridge_waits_for_complete_archive_and_preserves_result(tmp_path):
    incoming, queue = tmp_path / 'incoming', tmp_path / 'queue'
    item = ticket(incoming)
    admit(incoming, queue)
    assert not list(queue.iterdir())
    (item / 'Gelu_impl.tar.gz').write_bytes(b'candidate')
    admit(incoming, queue)
    target = queue / item.name
    (target / 'result.json').write_text('trusted result')
    (item / 'cancel').touch()
    admit(incoming, queue)
    assert (target / 'result.json').read_text() == 'trusted result'
    assert (target / 'cancel').exists()


def test_bridge_rejects_corrupt_archive_and_changed_request(tmp_path):
    incoming, queue = tmp_path / 'incoming', tmp_path / 'queue'
    item = ticket(incoming)
    (item / 'Gelu_impl.tar.gz').write_bytes(b'partial')
    with pytest.raises(ValueError, match='checksum'):
        admit(incoming, queue)
    assert not list(queue.iterdir())
    (item / 'Gelu_impl.tar.gz').write_bytes(b'candidate')
    admit(incoming, queue)
    request = item / 'request.json'
    record = json.loads(request.read_text())
    record['seed'] = 2
    request.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='reused'):
        admit(incoming, queue)
