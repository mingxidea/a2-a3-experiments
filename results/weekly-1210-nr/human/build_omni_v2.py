"""Version the personal-preference questionnaire without changing any pair or image bytes."""
import json
from zipfile import ZIP_STORED, ZipFile

from build_omni import BASE, csv_text, read, sha


v1_receipt = json.loads((BASE / "omni-panel-receipt.json").read_bytes())
v1_key_file = BASE / "omni_pairs_private.csv"
template = (BASE / "omni_v2_template.html").read_text(encoding="utf-8")
assert sha(v1_key_file.read_bytes()) == v1_receipt["private_key_sha256"]
assert sha((BASE / "omni_predictions.csv").read_bytes()) == v1_receipt["models_sha256"]
v1 = read(v1_key_file)
signature = dict(parent_audit_id=v1_receipt["audit_id"], version="personal_preference_v2",
                 axes=["personal_liking", "target_style_matching"], template_sha256=sha(template.encode()),
                 pair_layout_sha256=sha(json.dumps([{k:v for k,v in r.items() if k != "audit_id"}
                                                  for r in v1],sort_keys=True).encode()))
audit = sha(json.dumps(signature, sort_keys=True).encode())[:24]
v2 = [dict(r,audit_id=audit) for r in v1]
key = BASE / "omni_v2_pairs_private.csv"
key.write_bytes(csv_text(v2).encode())
bundle = BASE / "Omni-离线盲评-v2.zip"
with ZipFile(BASE / "Omni-离线盲评.zip") as source, ZipFile(bundle,"w",compression=ZIP_STORED) as dest:
    payload = json.loads(source.read("index.html").decode().split("const data=",1)[1].split(",items=data.pairs",1)[0])
    assert [r["pair_id"] for r in payload["pairs"]] == [r["pair_id"] for r in v2]
    payload.update(audit_id=audit, version=signature["version"])
    dest.writestr("index.html",template.replace("__PAYLOAD__",json.dumps(payload,ensure_ascii=False)))
    dest.writestr("阅读说明.txt","解压后，用浏览器双击 index.html。保留 media 文件夹。此版本分别采集个人喜欢和风格匹配。")
    for name in source.namelist():
        if name.startswith("media/"):
            dest.writestr(name,source.read(name))
record = {**v1_receipt, **signature, "audit_id":audit,"private_key_sha256":sha(key.read_bytes()),
          "public_zip_sha256":sha(bundle.read_bytes())}
(BASE / "omni-v2-panel-receipt.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
print(audit)
