# -*- coding: utf-8 -*-
"""扫各部署包zip里的模型代数, 定位1353代来源."""
import zipfile, re, json
from pathlib import Path

for z in sorted(Path('.').glob('部署包_*.zip')):
    try:
        with zipfile.ZipFile(z) as zf:
            nl = zf.namelist()
            names = [n for n in nl if '/models/' in n and n.endswith('.txt')
                     and 'meta' not in n]
            gens = {}
            for n in names:
                txt = zf.read(n).decode('utf-8', errors='ignore')
                m = re.search(r'max_feature_idx[= ]+(\d+)', txt)
                if m:
                    g = int(m.group(1)) + 1
                    gens.setdefault(g, []).append(n.split('/')[-1])
            metas = [n for n in nl if n.endswith('models/meta.json')]
            fcn = None
            if metas:
                fcn = len(json.loads(zf.read(metas[0]).decode('utf-8'))
                           .get('feature_cols', []))
            print(f'{z.name}: 模型代={sorted(gens)} meta={fcn}')
            for g, fs in gens.items():
                if g != fcn:
                    print(f'   !! {g}代文件(与meta不符): {fs[:6]}'
                          f'{"..." if len(fs) > 6 else ""}')
    except Exception as e:
        print(z.name, 'ERR', e)
