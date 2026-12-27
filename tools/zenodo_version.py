"""Prepare a new version of our Zenodo record after a GitHub release.

    python3 tools/zenodo_version.py check                    test the token, change nothing
    python3 tools/zenodo_version.py draft v1.1.0 code.zip    prepare a draft with a new zip file

The draft keeps the text and the films of the last version. Only the zip file, the version number and the
date change. The script never publishes: a person looks at the draft on Zenodo and clicks "Publish".
It can be run again if it stops half way. It needs the environment variable ZENODO_TOKEN (deposit:write).
"""
import datetime, hashlib, json, os, re, sys, urllib.error, urllib.request

BASE = os.environ.get('ZENODO_BASE', 'https://zenodo.org')
CONCEPT = '25699567'  # stands for all versions, Zenodo redirects it to the newest one
ZIP = 'loops-undo-the-push-code-and-data.zip'
# The records speak the first format, the file lists only the second one.
JSON = 'application/vnd.inveniordm.v1+json, application/json;q=0.5'


def call(method, path, body=None, raw=None, auth=True):
    h = {'Accept': JSON, 'User-Agent': 'zenodo-version-script/1.0'}
    data = None
    if auth:
        h['Authorization'] = 'Bearer ' + os.environ['ZENODO_TOKEN'].strip()
    if raw is not None:
        data, h['Content-Type'] = raw, 'application/octet-stream'
    elif body is not None:
        data, h['Content-Type'] = json.dumps(body).encode(), 'application/json'
    req = urllib.request.Request(BASE + '/api' + path, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            t = r.read()
            return json.loads(t) if t else {}
    except urllib.error.HTTPError as e:
        sys.exit(f'Zenodo answered {e.code} to {method} {path}: {e.read()[:600].decode(errors="replace")}')


def files(path):
    return {f['key']: f.get('checksum') for f in call('GET', path).get('entries', [])}


def check():
    call('GET', '/user/records?size=1')
    print('The token is valid. Its right to write shows only when a draft is made. Nothing was changed.')


def draft(tag, zip_path):
    if not re.fullmatch(r'v\d+\.\d+\.\d+', tag):
        sys.exit(f'The release tag must look like v1.1.0, not {tag!r}')
    version, blob = tag[1:], open(zip_path, 'rb').read()
    last = call('GET', f'/records/{CONCEPT}', auth=False)
    if last['metadata'].get('version') == version:
        sys.exit(f'Version {version} is already published on Zenodo')
    old = files(f'/records/{last["id"]}/files')
    d = call('POST', f'/records/{last["id"]}/versions')
    p = f'/records/{d["id"]}/draft'
    if not files(p + '/files'):
        call('POST', p + '/actions/files-import')
    if ZIP in files(p + '/files'):
        call('DELETE', f'{p}/files/{ZIP}')
    call('POST', p + '/files', [{'key': ZIP}])
    call('PUT', f'{p}/files/{ZIP}/content', raw=blob)
    call('POST', f'{p}/files/{ZIP}/commit')

    d = call('GET', p)
    new = {k: d[k] for k in ('access', 'metadata', 'custom_fields', 'pids') if k in d}
    new['files'] = {'enabled': True}
    new['metadata'].update(version=version, publication_date=datetime.date.today().isoformat())
    r = call('PUT', p, new)
    if r.get('errors'):
        sys.exit(f'Zenodo does not accept the metadata: {r["errors"]}')

    want = dict(old, **{ZIP: 'md5:' + hashlib.md5(blob).hexdigest()})
    got = files(p + '/files')
    if got != want:
        sys.exit(f'The files in the draft are not as expected.\nexpected {want}\nfound    {got}')
    msg = f'Draft for version {version} is ready. Check it and click "Publish": https://zenodo.org/uploads/{d["id"]}'
    print(msg)
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        open(os.environ['GITHUB_STEP_SUMMARY'], 'a').write(msg + '\n')


if __name__ == '__main__':
    if not os.environ.get('ZENODO_TOKEN', '').strip():
        sys.exit('ZENODO_TOKEN is missing. Add it under Settings > Secrets and variables > Actions.')
    if sys.argv[1:] == ['check']:
        check()
    elif len(sys.argv) == 4 and sys.argv[1] == 'draft':
        draft(*sys.argv[2:])
    else:
        sys.exit(__doc__)
