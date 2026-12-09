import { execFileSync } from 'node:child_process';
import { describe, expect, it } from 'vitest';

const FIXTURE = String.raw`
import importlib.util
import json
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

spec = importlib.util.spec_from_file_location('export_tflite', Path.cwd() / 'scripts/export-tflite.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

prefix = b'\x1c\x00\x00\x00synthetic-flatbuffer'
with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)

    def create_file(name, date, zip_date, extra=False):
        target = root / name
        with ZipFile(target, 'w') as archive:
            info = ZipInfo('metadata.json', date_time=zip_date)
            info.compress_type = ZIP_DEFLATED
            archive.writestr(
                info,
                json.dumps({'description': 'synthetic', 'date': date, 'names': {'0': 'person'}}).encode('utf-8'),
            )
            if extra:
                archive.writestr('unexpected.txt', b'do not discard me')
        target.write_bytes(prefix + target.read_bytes())
        return target

    first = create_file('first.tflite', '2026-01-01T01:02:03+00:00', (2026, 1, 1, 1, 2, 4))
    second = create_file('second.tflite', '2027-02-03T04:05:06+00:00', (2027, 2, 3, 4, 5, 6))
    module.normalize_tflite_metadata(first)
    module.normalize_tflite_metadata(second)
    deterministic = first.read_bytes() == second.read_bytes()

    once = first.read_bytes()
    module.normalize_tflite_metadata(first)
    idempotent = first.read_bytes() == once

    with ZipFile(first) as archive:
        info = archive.infolist()[0]
        metadata = json.loads(archive.read(info))

    raw = root / 'raw.tflite'
    raw.write_bytes(prefix)
    module.normalize_tflite_metadata(raw)

    multi = create_file('multi.tflite', '2026-01-01T00:00:00+00:00', (2026, 1, 1, 0, 0, 0), extra=True)
    multi_before = multi.read_bytes()
    rejected = False
    try:
        module.normalize_tflite_metadata(multi)
    except ValueError:
        rejected = True

    print(json.dumps({
        'deterministic': deterministic,
        'idempotent': idempotent,
        'prefixPreserved': first.read_bytes().startswith(prefix),
        'metadataDate': metadata['date'],
        'zipDate': info.date_time,
        'compression': info.compress_type,
        'description': metadata['description'],
        'rawUnchanged': raw.read_bytes() == prefix,
        'multiEntryRejected': rejected,
        'multiEntryUnchanged': multi.read_bytes() == multi_before,
    }))
`;

describe('LiteRT export metadata normalization', () => {
  it('is deterministic and idempotent without changing the model prefix or dropping archive data', () => {
    const result = JSON.parse(execFileSync('python3', ['-c', FIXTURE], { encoding: 'utf8', timeout: 10_000 }));
    expect(result).toEqual({
      deterministic: true,
      idempotent: true,
      prefixPreserved: true,
      metadataDate: '1980-01-01T00:00:00+00:00',
      zipDate: [1980, 1, 1, 0, 0, 0],
      compression: 0,
      description: 'synthetic',
      rawUnchanged: true,
      multiEntryRejected: true,
      multiEntryUnchanged: true,
    });
  });
});
