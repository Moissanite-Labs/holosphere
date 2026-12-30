"""Standalone deterministic certificate checker for the frozen-LFM3 local
covariance and paired zero-shock birth study.

Pure stdlib. No Torch, network or GPU needed. Run from the study directory:

    python3 -I -B verify_covariance_and_birth.py
    python3 -I -O -B verify_covariance_and_birth.py
    python3 -I -B -W error verify_covariance_and_birth.py

All three modes must return 0 with empty stderr and byte-identical stdout.
"""

from fractions import Fraction as F
from pathlib import Path
from hashlib import sha256
from itertools import product
from statistics import median
import ast, json, re, random, math

ROOT = Path(__file__).resolve().parent
SHA = re.compile("[0-9a-f]{64}")
LIMIT = F(36, 5) * 2**30
NAMES = ("wiki", "python", "arabic")

# --- Pinned SHA-256 of every committed artifact (public redacted set) ---
FILE_HASHES = {
    "LINEAGE_RECEIPT.json": "3eb5e4754c92e9a33844b59a3bcc21788c4171a584a82609c43cd7fdac06bb30",
    "PREREGISTRATION.json": "c25f6602a7343b3a1e1a8557a10a7971fee2b153a5196b7d430ecb4cf797d24c",
    "plans/arabic.json": "3ce773af664cf92e1fcb215e315e024db23755d55c35323fc0e123bd254f0f1b",
    "plans/python.json": "01bcace524769bf8c17a7324d422a81feb6ef8e6c87987f98414e8a9e8408c52",
    "plans/sources.json": "d67160dae19da22d9fdb5fb47768f8e19980f840cfac28bcce79785612febd73",
    "plans/wiki.json": "592c18ab0335695c7bd0d55c53842763406b88575cd11ea889686701622d41c0",
    "receipts/arabic_cold.json": "53a158d098bb218970bf0492cca4b6bfd34fcaf525be27820b96bb8adc120d18",
    "receipts/arabic_cold.log": "17facbc09d7a31647d6f48470ba72c58d62c75f56c6ec970b3bda3aac3a32fcf",
    "receipts/arabic_warm.json": "4d703d34a7560b7b7dc96c48384bfaffece836e3a87e677606f5a18aa9f9afa7",
    "receipts/arabic_warm.log": "c374975ec497adc15201664e5af3959970d9003c937584de0d22442fba75e623",
    "receipts/birth.json": "a1ee3d7c62b2eaa568c10b176150df6c74fb254da0c3a55364e4397701799f52",
    "receipts/birth.log": "5354d4aebcb97dc0b1a0eb5214f766118ff5a9180fd86ba2cbaa774b1faf0131",
    "receipts/python_cold.json": "42337d81bdf01c7bc6726c7908cfec018068d4a9048868c04697b43d1599ca6b",
    "receipts/python_cold.log": "2f763121d37dd3babdfa5d1119c820cd28d11b91f0f0401eb0b8e10dba926b95",
    "receipts/python_warm.json": "73c4c1dff5b5f9701c53575d4b885a479c0d8bb259ab13beeee59075c32e31e4",
    "receipts/python_warm.log": "ec77e9b4f5b7342ece07e6d4325bd82343745b6842021ec2ef74ba9cf46b0afa",
    "receipts/wiki_cold.json": "767318a0c76a030e74f9cbaea9f564f05f50c1e5bbede8946739b84b95944f0e",
    "receipts/wiki_cold.log": "372470021cc953f23dd7c6e195aa6fe47dc219320eb495919a40a12cceddf464",
    "receipts/wiki_cold_admission.log": "a2a9b95674cf352ea730ca8d53cd06e01d1ae19580dbd3973f19c6c55d64b706",
    "receipts/wiki_warm.json": "93b0728c0884bb881d653e7f7ca90959fa01d5fbd83fe46de70da7f402c93b4e",
    "receipts/wiki_warm.log": "cd4a5d4e15df5581b45582468e92666a3aa4a8eec6f33609569114dbf0d8a8d3",
}

# --- Pinned hashes of original source files and weights (NOT redistributed) ---
# These bind each receipt to the exact code and receiver files that produced
# it. The original files remain in the private research bundle.
ORIGINAL_PREREG = "b5a7ae92442e226e594a84c32697e3ba7bc8f8a4b29bf7f43405ce8297b383be"
PREPARE_PY = "a95909ee6a9d04c60e82b86ae30727077432586ec2c1d0390d944c6f489b0b19"
COMMON_PY = "aed7106f28bbaafc377ddfc33511bd68d92e7c77f91d84d1ba6fc0caad32b808"
RECEIVERS_PY = "17b606a0b28e0a425de344d2d6482ad2ccdeb3088814ab9fee700d8d01469d84"
COVARIANCE_PY = "ff3662ca5e1f8494ae7a07454d53a1d4b5c799a2e977525845443c749988e443"
BIRTH_PY = "580fbf0a6749612f7e2b4d847b11ef69b02ddd4c9a9387731779c3103f93820e"
RUNTIME_PY = "5d080fb2eb39b64c9d6fc11df7bc7f91db481615bc6a4cb342ff00ada27165cc"
SAFETENSORS = {
    "wiki": "393717e2f7382ea672adf76385997ded173705065c8c17de7e69b8d30dfda327",
    "python": "f4f0bc4ba8fe94ee186eed93b074eee43248006a355b66f71385d80111c30a5d",
    "arabic": "54604284a762e6ed495ba77333e2fdccf4e4dc385c5755ba92dc9d8bc13a3f3b",
}
TELEMETRY_MANIFEST = "1c3ca8c209f1f9e85bebf386e4fea812b006b13baef3dbb1d884d6264d3378bc"

# Arm names used across receipts (public redacted names).
ARMS = [
    "raw_lut4", "ema_ctrl", "blind_pair", "u7_observer", "m2_cov",
    "observer_m2", "oracle_frame", "reflected_null", "shuffled_null",
    "reversed_null",
]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def hashfile(path):
    return sha256((ROOT / path).read_bytes()).hexdigest()


def digest(v):
    return sha256(
        json.dumps(v, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def read(path):
    def reject(s):
        raise ValueError("nonfinite JSON " + s)

    return json.loads((ROOT / path).read_text(), parse_float=F, parse_constant=reject)


def close(x, y, atol=F(1, 10**11)):
    check(abs(x - y) <= atol * max(1, abs(x), abs(y)), "numerical receipt mismatch")


def power(d, n):
    tr = d["trace_ns_mW_bytes"]
    check(len(tr) >= 2 and d["tokens"] == n, "samples")
    check(
        all(
            type(t) == type(p) == type(m) == int and 0 < p < 500000 and 0 < m < LIMIT
            for t, p, m in tr
        ),
        "board",
    )
    check(all(b[0] > a[0] for a, b in zip(tr, tr[1:])), "clock")
    s = F(tr[-1][0] - tr[0][0], 10**9)
    j = F(sum((b[0] - a[0]) * (a[1] + b[1]) for a, b in zip(tr, tr[1:])), 2 * 10**12)
    for k, x in dict(
        wall_s=s,
        tok_s=n / s,
        nvml_avg_power_w=j / s,
        energy_wh_run=j / 3600,
        energy_tok_per_j=n / j,
        energy_j_per_tok=j / n,
        latency_ms=1000 * s / n,
    ).items():
        close(d[k], x)


def cold(a, b):
    check(
        a["sha256"] == b["sha256"]
        and SHA.fullmatch(a["sha256"])
        and b["bit_errors"] == b["max_abs_diff"] == 0,
        "reload",
    )
    check(a["elements"] == b["elements"] == 512 * 128000, "head width")


def groups(rows, strict=False):
    components = []
    for row in rows:
        axes = [
            "root", "domain", "split_family", "source_lexer",
            "plan_sha256", "study",
        ]
        if strict:
            axes += ["model_tokenizer"]
        check(
            all(isinstance(row.get(k), str) and row[k].strip() for k in axes), "source"
        )
        keys = {(axis, row[axis].strip().casefold()) for axis in axes}
        check(
            row.get("files") and all(SHA.fullmatch(h) for h in row["files"].values()),
            "raw hashes",
        )
        keys.update(("raw", s) for s in row["files"].values())
        merged = []
        for component in components:
            if keys & component:
                keys |= component
            else:
                merged.append(component)
        components = merged + [keys]
    return len(components)


def gate(rows, deltas):
    check(len(rows) == len(deltas), "qualification")
    if groups(rows) < 3:
        return "insufficient"
    return "accepted" if all(d > 0 for d in deltas) else "insufficient"


def provenance(reg):
    check(
        hashfile("plans/sources.json") == reg["source_manifest_sha256"],
        "graph checksum",
    )
    check(read("plans/sources.json") == reg["graph"], "graph bytes")
    check(reg["graph"]["preparer"] == PREPARE_PY, "preparer pin")
    rows = reg["graph"]["lineages"]
    check(tuple(r["name"] for r in rows) == NAMES, "study set")
    check(groups(rows) == 3 and groups(rows, True) == 1, "study scope")
    seen = set()
    for r in rows:
        path = "plans/" + r["name"] + ".json"
        check(hashfile(path) == r["plan_sha256"], "study checksum")
        plan = read(path)
        check(
            all(plan[k] == v for k, v in r.items() if k != "plan_sha256"), "plan header"
        )
        check(plan.pop("study") == digest(plan), "study fingerprint")
        check(len(plan["windows"]) == 64, "windows")
        for split, n in [("train", 48), ("validation", 8), ("test", 8)]:
            ww = [w for w in plan["windows"] if w["split"] == split]
            check(len(ww) == n and digest(ww) == r["split_digests"][split], "split")
            for w in ww:
                check(
                    w["file"] in r["files"]
                    and w["start_char"] >= 0
                    and len(w["ids"]) == 64,
                    "window",
                )
                grams = {tuple(w["ids"][i : i + 8]) for i in range(57)}
                check(not seen & grams, "overlap")
                seen.update(grams)
    dup = [dict(rows[0], name=s) for s in ["train", "validation", "test"]]
    check(gate(dup, [1] * 3) == "insufficient", "clone gate")
    signs = list(product((-1, 1), repeat=3))
    check(
        sum(gate(rows, s) == "accepted" for s in signs) == 1
        and not any(gate(dup, s) == "accepted" for s in signs),
        "null",
    )
    return rows


def morph(shift=0, sign=-1, factor=2):
    # Affine branch and quadratic loss give an exact finite-step polynomial.
    x = [F(2, 3), F(-3, 5), F(7, 4)]
    phi = [F(2, 7), F(1, 4), F(-1, 9)]
    dot = lambda u, v: sum(a * b for a, b in zip(u, v, strict=True))
    base, target = F(4, 9), F(-5, 8)

    def out(a, b):
        return base + dot(a, x) + sign * dot(b, x)

    minus = [p + shift for p in phi]
    check(out(phi, minus) == base, "shock")
    g = base - target
    grad = [g * t for t in x]
    check([sign * g * t for t in x] == [-v for v in grad], "gradient sign")
    eta = F(1, 8192)
    a = [p - eta * v for p, v in zip(phi, grad)]
    b = [p + eta * v for p, v in zip(minus, grad)]
    change = ((out(a, b) - target) ** 2 - g * g) / 2
    linear = -factor * eta * dot(grad, grad)
    check(
        change == linear + 2 * eta**2 * dot(grad, x) ** 2 and change < 0,
        "first derivative",
    )
    return linear, change


def study(w, c, row, arms):
    check(w["study"] == c["study"] == row["study"], "binding")
    check(
        w["weights_sha256"]
        == c["weights_sha256"]
        == SAFETENSORS[row["name"]],
        "weights",
    )
    check(
        w["receivers_sha"] == c["receivers_sha"] == RECEIVERS_PY,
        "receivers",
    )
    check(
        w["layout"]
        == dict(changed=153, extra_bytes=0, extra_flops=0, bytes=1304068752),
        "layout",
    )
    check(set(w["receiver_bytes"].values()) == {16384}, "storage")
    check(set(w["arms"]) == set(c["arms"]) == set(arms), "arms")
    for arm in arms:
        a, b = w["arms"][arm], c["arms"][arm]
        cold(a["logits"], b["logits"])
        for item in (a, b):
            power(item["power"], 512)
            if arm in ("u7_observer", "observer_m2", "reversed_null"):
                check(
                    0 <= item["scan"]["discrepancy"] <= F(1, 10**12)
                    and 0 < item["scan"]["max_alpha"] < 1,
                    "scan",
                )
            for key in ("kl", "nll"):
                v = item["test"]["window_" + key]
                check(len(v) == 8, "window count")
                close(sum(v) / 8, item["test"][key])
            close(F(math.exp(float(item["test"]["nll"]))), item["test"]["ppl"])
        check(a["test"] == b["test"], "cold metrics")
    raw, m2, null = [
        w["arms"][k]["test"] for k in ("raw_lut4", "m2_cov", "reflected_null")
    ]
    return raw["kl"] - m2["kl"], sum(
        y < x for x, y in zip(raw["window_kl"], null["window_kl"])
    )


def birth_point(d):
    check(d["held_bit_errors"] == d["held_shock"] == 0, "held-out identity")
    check(d["shock"] == d["logit_shock"] == d["opposite"] == 0, "pair identity")
    check(d["g2"] > 0 and d["actual"] < 0 and d["eta"] == F(1, 100000), "descent")
    close(d["predicted"], -2 * d["eta"] * d["g2"], F(1, 10**16))
    close(d["actual"] - d["predicted"], d["residual"], F(1, 10**16))
    check(-F(1, 10**12) <= d["residual"] <= d["bound"] + F(1, 10**12), "curvature")


def births(data):
    seen = set()
    for name in NAMES:
        for seed in ("6061", "6067", "6073"):
            d = data[name][seed]
            check(d["graph_sha256"] not in seen and d["graph_test"] == 1024, "graph")
            seen.add(d["graph_sha256"])
            arms = d["arms"]
            check(
                set(arms)
                == set(
                    "static paired unpaired global_cosine reset_cosine df_eff shuffled dead".split()
                ),
                "birth arms",
            )
            for k, arm in arms.items():
                power(arm["power"], 16384)
                if k in ("paired", "global_cosine", "reset_cosine", "df_eff"):
                    birth_point(arm["birth"])
                close(arm["joint"], (arm["nll"] + arm["graph_nll"]) / 2)
            check(
                arms["dead"]["birth"]["g2"] == 0
                and arms["unpaired"]["birth"]["logit_shock"] > 0,
                "controls",
            )
            check(
                arms["df_eff"]["lambda_disp"] == 2 * arms["paired"]["lambda_disp"] + 1,
                "df_eff",
            )


def load_data():
    pins = dict(FILE_HASHES)
    out = {}
    receipt_files = [k for k in pins if k.startswith("receipts/") and k.endswith(".json")]
    check(len(receipt_files) == 7, "receipt inventory")
    for path in receipt_files:
        check(hashfile(path) == pins[path], "receipt checksum " + path)
        d = read(path)
        m = d["meta"]
        stem = Path(path).stem
        script_pin = {
            "birth": BIRTH_PY,
        }.get(stem, COVARIANCE_PY)
        check(
            m["prereg"] == ORIGINAL_PREREG
            and "RTX 3080" in m["device"]
            and m["script"] == script_pin,
            "device/code",
        )
        check(
            m["runtime"] == RUNTIME_PY
            and m["common"] == COMMON_PY,
            "dispatch",
        )
        check(
            m["cleanup_bytes"] == 0
            and max(m[k] for k in ("peak_nvml", "peak_allocated", "peak_reserved"))
            < LIMIT,
            "VRAM",
        )
        log_path = str(Path(path).with_suffix(".log"))
        if log_path in pins:
            check(hashfile(log_path) == pins[log_path], "log checksum " + log_path)
            log = (ROOT / log_path).read_text()
            match = re.search(r"post_exit_mib=(\d+) rc=0", log)
            check(match and int(match[1]) < 50, "post-exit " + stem)
        out[stem] = d["result"]
    # Admission log has no JSON counterpart.
    adm = "receipts/wiki_cold_admission.log"
    check(hashfile(adm) == pins[adm], "admission log checksum")
    return out


def mutations(rows, data):
    caught = []

    def reject(label, fn, *args):
        try:
            fn(*args)
        except ValueError:
            caught.append(label)
        else:
            raise RuntimeError("undetected mutation " + label)

    def accept(g, d=(1, 1, 1)):
        check(gate(g, d) == "accepted", "veto")

    a, b, c = rows
    for key in [
        "root", "domain", "split_family", "study", "source_lexer", "plan_sha256",
    ]:
        reject(key, accept, [a, b, dict(c, **{key: " " + a[key].upper() + " "})])
    reject(
        "raw alias",
        accept,
        [a, b, dict(c, files={"aliased": next(iter(a["files"].values()))})],
    )
    reject("lost raw", accept, [a, b, dict(c, files={})])
    reject("forged pin", accept, [a, b, dict(c, files={"unknown": "x"})])
    reject("bridge", accept, [a, b, c, dict(a, root=b["root"])])
    reject("zero", accept, rows, [1, 0, 1])
    reject("negative", accept, rows, [1, 1, -1])
    reject("twin mismatch", morph, 1)
    reject("branch addition", morph, 0, 1)
    reject("single factor", morph, 0, -1, 1)
    z = data["python_warm"]["arms"]["raw_lut4"]
    log = data["python_cold"]["arms"]["raw_lut4"]["logits"]
    for k, v in [
        ("max_abs_diff", 1),
        ("bit_errors", 1),
        ("elements", 1),
        ("sha256", "0" * 64),
    ]:
        reject(k, cold, z["logits"], dict(log, **{k: v}))
    for k in [
        "energy_j_per_tok",
        "energy_tok_per_j",
        "nvml_avg_power_w",
        "energy_wh_run",
        "tokens",
    ]:
        reject(k, power, dict(z["power"], **{k: 0}), 512)
    reject(
        "clock",
        power,
        dict(
            z["power"],
            trace_ns_mW_bytes=list(reversed(z["power"]["trace_ns_mW_bytes"])),
        ),
        512,
    )
    point = data["birth"]["wiki"]["6061"]["arms"]["paired"]["birth"]
    for k in ["shock", "opposite", "residual", "predicted", "actual"]:
        reject(k, birth_point, dict(point, **{k: 1}))
    check(len(caught) >= 20, "mutation coverage")
    return len(caught)


def decisions(data, rows, gains, reflection):
    upstream = read("LINEAGE_RECEIPT.json")
    check(
        upstream["independent"]["status"]
        == upstream["permuted"]["status"]
        == gate(rows, gains),
        "upstream verdict",
    )
    check(
        upstream["clones"]["effective_lineages"]
        == upstream["pooled"]["effective_lineages"]
        == 1,
        "upstream clone",
    )
    check(
        all(F(upstream["exact_gain"][n]) == g for n, g in zip(NAMES, gains)),
        "upstream contrasts",
    )

    def total(k):
        return sum(data[n + "_warm"]["arms"][k]["test"]["kl"] for n in NAMES)

    def wins(k):
        return total(k) < min(total("blind_pair"), total("m2_cov"))

    def wiki_gate(k):
        a = data["wiki_warm"]["arms"]
        for size, count in [("256", 8), ("512", 32)]:

            def score(arm):
                x = a[arm]["supplement"][size]
                check(len(x["window_kl"]) == count, "extra windows")
                close(sum(x["window_kl"]) / count, x["kl"])
                return x["kl"]

            best = min(score(arm) for arm in ("raw_lut4", "ema_ctrl", "blind_pair"))
            if 100 * (best - score(k)) < 2 * score("raw_lut4"):
                return False
        return True

    votes = []
    for n in NAMES:
        count = 0
        for v in data["birth"][n].values():
            a = v["arms"]
            paired = a["paired"]
            b = min(
                (a[k] for k in ("static", "global_cosine", "reset_cosine")),
                key=lambda i: i["joint"],
            )
            count += int(
                paired["joint"] < b["joint"]
                and paired["correct"] == 1024
                and abs(paired["power"]["wall_s"] / b["power"]["wall_s"] - 1)
                <= F(1, 20)
            )
        votes.append(count)
    ok = gate(rows, gains) == "accepted" and reflection == 0 and wiki_gate("m2_cov")
    print(
        "M2 frozen source gate", ok,
        "| U7 beats both", wins("u7_observer"),
        "| observer+M2 beats both", wins("observer_m2"),
    )
    print("birth promotion votes", votes, "| promote", min(votes) >= 2)


def main():
    # Integrity: every committed file matches its pinned SHA-256.
    for path, expected in FILE_HASHES.items():
        check(hashfile(path) == expected, "integrity " + path)

    reg = read("PREREGISTRATION.json")
    rows = provenance(reg)
    data = load_data()
    arms = reg["covariance"]["arms"]
    results = [
        study(data[n + "_warm"], data[n + "_cold"], r, arms)
        for n, r in zip(NAMES, rows)
    ]
    gains = [d[0] for d in results]
    wins = sum(d[1] for d in results)
    linear, change = morph()
    births(data["birth"])
    count = mutations(rows, data)
    decisions(data, rows, gains, wins)
    print(
        "source classes 3 | clones insufficient | tokenizer sensitivity 1 | measured",
        gate(rows, gains),
        "| reflected wins",
        wins,
    )
    print("PASS | exact birth 0 | linear", linear, "| finite quadratic change", change)
    print(
        "PASS | rejected mutations",
        count,
        "| GPU JSONs",
        len([k for k in FILE_HASHES if k.endswith(".json") and k.startswith("receipts/")]),
        "| telemetry",
        TELEMETRY_MANIFEST,
    )


if __name__ == "__main__":
    main()
