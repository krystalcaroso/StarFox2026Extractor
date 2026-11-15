#!/usr/bin/env python3
"""Export all game text (data/eclipse/locs/*.locs_strings) as CSV tables, one column per language.

Each entry has an `id`, a translation type (translate / placeholder / draft / universal_text) and
attributes; voice lines carry `vo.speaker`. The translation with no language is US English.

Output: text_out/<file>.csv for each strings file, plus text_out/_all.csv with a `file` column.
UTF-8 with BOM so spreadsheet apps detect the encoding.

usage: python -I tools/text_export.py extracted text_out
"""
import csv, glob, json, os, sys

LANGS = [(None, 'en-us'), (('en', 'gb'), 'en-gb'), (('fr', 'fr'), 'fr-fr'), (('fr', 'ca'), 'fr-ca'),
         (('de', 'de'), 'de-de'), (('es', 'es'), 'es-es'), (('es', '419'), 'es-419'), (('it', 'it'), 'it-it'),
         (('pt', 'br'), 'pt-br'), (('nl', 'nl'), 'nl-nl'), (('ja', 'jp'), 'ja-jp'), (('ko', 'kr'), 'ko-kr'),
         (('zh', 'cn'), 'zh-cn'), (('zh', 'tw'), 'zh-tw')]
HEAD = ['id', 'type', 'speaker'] + [c for _, c in LANGS]

def rows(path):
    for o in json.load(open(path, encoding='utf-8'))['segments'][0]['exported_objects']:
        if 'translations' not in o or 'id' not in o: continue
        attrs = {x.get('name'): x.get('string_value') for x in o.get('attributes') or []}
        tr = {}
        for t in o['translations']:
            l = t.get('language')
            k = (l['language'].removeprefix('k_language_'), l['country'].removeprefix('k_country_')) if l else None
            tr[k] = t.get('text', '').replace('\r\n', '\n')
        yield [o['id'], o.get('type', '').removeprefix('k_locs_translation_type_'), attrs.get('vo.speaker') or ''] + \
              [tr.get(k, '') for k, _ in LANGS]

def write(path, head, rs):
    with open(path + '.part', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f); w.writerow(head); w.writerows(rs)
    os.replace(path + '.part', path)

def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    allr = []
    for p in sorted(glob.glob(os.path.join(src, 'data/eclipse/locs/*.locs_strings'))):
        name = os.path.basename(p)[:-len('.locs_strings')]
        rs = list(rows(p))
        write(os.path.join(out, name + '.csv'), HEAD, rs)
        allr += [[name] + r for r in rs]
    write(os.path.join(out, '_all.csv'), ['file'] + HEAD, allr)
    print('files', len(glob.glob(os.path.join(out, '*.csv'))) - 1, 'entries', len(allr))

if __name__ == '__main__':
    main()
