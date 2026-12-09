"""Bridge immutable candidate tickets to an authenticated CPU judge controller."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time


def admit(incoming, queue):
    queue.mkdir(parents=True, exist_ok=True)
    for path in incoming.iterdir():
        if not re.fullmatch(r'[a-f0-9]{32}', path.name) or not path.is_dir() or path.is_symlink():
            continue
        request = path / 'request.json'
        if not request.is_file() or request.is_symlink():
            continue
        raw = request.read_bytes()
        record = json.loads(raw)
        op = record['op_name']
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', op):
            raise ValueError('Invalid operator name')
        archive = path / (op + '_impl.tar.gz')
        if not archive.is_file() or archive.is_symlink() or archive.stat().st_size > 2000000:
            continue
        if hashlib.sha256(archive.read_bytes()).hexdigest() != record['candidate_sha256']:
            raise ValueError('Candidate archive checksum mismatch')
        target = queue / path.name
        if target.exists():
            if (target / 'request.json').read_bytes() != raw:
                raise ValueError('Queue request ID reused with different content')
            if (path / 'cancel').is_file():
                (target / 'cancel').touch()
            continue
        staging = queue / ('.' + path.name + '.incoming')
        staging.mkdir(exist_ok=True)
        (staging / archive.name).write_bytes(archive.read_bytes())
        (staging / 'request.json').write_bytes(raw)
        if (path / 'cancel').is_file():
            (staging / 'cancel').touch()
        os.replace(staging, target)
        print('admitted', path.name, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--local-run', type=Path, required=True)
    parser.add_argument('--remote-run', required=True)
    parser.add_argument('--host', required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--identity', required=True)
    parser.add_argument('--known-hosts', required=True)
    args = parser.parse_args()
    incoming = args.local_run / 'bridge-incoming'
    incoming.mkdir(parents=True, exist_ok=True)
    ssh = shlex.join(['ssh', '-i', args.identity, '-p', str(args.port), '-o', 'BatchMode=yes',
                     '-o', 'StrictHostKeyChecking=accept-new', '-o', 'UserKnownHostsFile=' + args.known_hosts,
                     '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=3'])
    remote = 'tiger@[' + args.host + ']:' + args.remote_run
    def sync(source, destination, filters=(), delete=False):
        subprocess.run(['rsync', '-rt', '--timeout=40', '-e', ssh,
                        *(['--delete'] if delete else []), *filters, source, destination], check=True, timeout=55)
    response_filters = ['--include=*/', '--include=result.json', '--include=infrastructure-error.json',
                        '--include=compiler-evidence.json', '--exclude=*']
    while True:
        try:
            sync(remote + '/managed-queue/', str(incoming) + '/',
                 ['--include=*/', '--include=request.json', '--include=*_impl.tar.gz', '--include=cancel', '--exclude=*'])
            admit(incoming, args.local_run / 'managed-queue')
            sync(str(args.local_run / 'managed-queue') + '/', remote + '/managed-queue/', response_filters)
            sync(str(args.local_run / 'controller') + '/', remote + '/controller/',
                 ['--include=platform-health.json', '--include=auth-required.json', '--exclude=*'], delete=True)
            acceptance = args.local_run / 'acceptance.json'
            if acceptance.is_file():
                sync(str(acceptance), remote + '/')
            # Last: a fresh mirrored heartbeat means all transports just succeeded.
            sync(str(args.local_run / 'managed-queue/controller-heartbeat'), remote + '/managed-queue/')
            status = {'ok': True, 'checked_at': time.time()}
        except Exception as exc:
            status = {'ok': False, 'checked_at': time.time(), 'error': str(exc)}
            print(json.dumps(status), flush=True)
        temporary = args.local_run / '.bridge-health.new'
        temporary.write_text(json.dumps(status))
        temporary.replace(args.local_run / 'bridge-health.json')
        time.sleep(3)


if __name__ == '__main__':
    main()
