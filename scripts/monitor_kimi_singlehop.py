"""Keep the RAM-backed run accessible and copy evidence locally until terminal.

No GPU submission or resubmission. Remote operations only read diagnostic files.
"""
import argparse
import base64
import datetime
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--remote-dir', required=True)
    ap.add_argument('--local-dir', type=Path, required=True)
    ap.add_argument('--summary-mode', choices=('singlehop', 'prefill-probe', 'prefill-model', 'prefill-quality'), default='singlehop')
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    dest = args.local_dir.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', '-o', 'StrictHostKeyChecking=yes',
           '-o', 'IdentitiesOnly=yes', '-o', 'ServerAliveInterval=20', '-o', 'ServerAliveCountMax=3',
           '-i', str(Path.home() / '.ssh/id_ed25519_uwaterloo_ece621'), 'group1@ece-nebula20.eng.uwaterloo.ca']
    keeper = subprocess.Popen(ssh + ['cat >/dev/null'], stdin=subprocess.PIPE,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    code = """import base64,json,sys
from pathlib import Path
p=Path(sys.argv[1])
names=['events.jsonl','status','protocol.json','source.sha256','environment.txt','nvidia-smi.txt','cpu-tests.log','prepare.log']
names += [f.name for f in p.glob('gpu_job_*.log')]
print(json.dumps({'directory_exists':p.is_dir(),'files':{name:base64.b64encode((p/name).read_bytes()).decode() for name in names if (p/name).is_file()}}))
"""
    command = 'python3 -c ' + shlex.quote(code) + ' ' + shlex.quote(args.remote_dir)
    monitor = {'status': 'STARTING', 'remote_dir': args.remote_dir}
    errors = 0
    try:
        for _ in range(240):  # bounded to roughly four hours, including queue wait
            try:
                response = subprocess.run(ssh + [command], capture_output=True, text=True, timeout=45, check=True)
                payload = json.loads(response.stdout)
                if not payload['directory_exists']:
                    raise RuntimeError('Remote diagnostic directory disappeared')
                for name, encoded in payload['files'].items():
                    data = base64.b64decode(encoded)
                    temporary = dest / (name + '.part')
                    temporary.write_bytes(data)
                    temporary.replace(dest / name)
                status = (dest / 'status').read_text().strip() if (dest / 'status').exists() else 'QUEUED'
                rows = []
                if (dest / 'events.jsonl').exists():
                    for line in (dest / 'events.jsonl').read_text().splitlines():
                        try:
                            rows.append(json.loads(line))
                        except json.JSONDecodeError:
                            break  # concurrent writer may have an incomplete final line
                last = rows[-1] if rows else {}
                monitor = {'status': status, 'remote_dir': args.remote_dir,
                           'last_sync_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                           'last_event': last.get('event'), 'last_event_utc': last.get('time_utc'),
                           'prefill_tokens': next((r['tokens'] for r in reversed(rows) if r['event'] in ('prefill_progress', 'common_prefill_complete')), 0),
                           'quality_rows': sum(r['event'] == 'quality' for r in rows)}
                errors = 0
                if status in ('COMPLETE', 'STOPPED_GATE'):
                    summary_path = dest / 'summary.json'
                    if not summary_path.exists():
                        script = {'singlehop': 'summarize_kimi_1m_singlehop.py', 'prefill-probe': 'summarize_kimi_prefill_flash.py',
                                  'prefill-quality': 'summarize_kimi_prefill_quality.py', 'prefill-model': 'summarize_kimi_prefill_model.py'}[args.summary_mode]
                        command_args = [sys.executable, str(root / 'analysis' / script),
                                        '--events', str(dest / 'events.jsonl'), '--output', str(summary_path)]
                        if args.summary_mode in ('singlehop', 'prefill-model'):
                            command_args += ['--protocol', str(dest / 'protocol.json')]
                        result = subprocess.run(command_args, capture_output=True, text=True)
                        (dest / 'summary-validation.log').write_text(result.stdout + result.stderr)
                        monitor['summary_validation_passed'] = result.returncode == 0
                    else:
                        monitor['summary_validation_passed'] = True
                if status in ('COMPLETE', 'STOPPED_GATE') or status.startswith('FAILED'):
                    (dest / 'monitor-state.json').write_text(json.dumps(monitor, indent=2) + '\n')
                    return
            except Exception as exc:
                errors += 1
                monitor.update(last_error=str(exc), consecutive_errors=errors,
                               last_attempt_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
                if errors >= 10:
                    monitor['status'] = 'CONNECTION_LOST'
                    (dest / 'monitor-state.json').write_text(json.dumps(monitor, indent=2) + '\n')
                    return
            (dest / 'monitor-state.json').write_text(json.dumps(monitor, indent=2) + '\n')
            time.sleep(60)
        monitor['status'] = 'MONITOR_TIMEOUT'
        (dest / 'monitor-state.json').write_text(json.dumps(monitor, indent=2) + '\n')
    finally:
        keeper.stdin.close()
        try:
            keeper.wait(timeout=10)
        except subprocess.TimeoutExpired:
            keeper.terminate()


if __name__ == '__main__':
    main()
