"""Local, self-contained Persian results report. No web resources or external requests."""

from __future__ import annotations

import base64
from html import escape
from statistics import mean

import numpy as np

from .settings import BAND_LABELS, BANDS

DIGITS = str.maketrans("0123456789.-", "۰۱۲۳۴۵۶۷۸۹٫−")


def fa(value, places=None):
    if value is None:
        return "—"
    if isinstance(value, (int, float, np.number)) and not np.isfinite(value):
        return "—"
    v = str(value) if places is None else f"{value:.{places}f}"
    return '<bdi dir="ltr">' + escape(v.translate(DIGITS)) + "</bdi>"


def en(t):
    return '<bdi dir="ltr" lang="en">' + escape(str(t)) + "</bdi>"


def review_text(message):
    labels = {
        "pair_cos_lt_0.80": "شباهت جفت کمتر از ۰٫۸۰",
        "other_runners_cos_lt_0.80": "شباهت به سایر دوندگان کمتر از ۰٫۸۰",
        "close_assignment": "تطبیق نزدیک",
        "start_cos_lt_0.80": "شباهت شروع‌های متفاوت کمتر از ۰٫۸۰",
        "few_converged_starts": "کمتر از دو برازش همگرای معتبر",
        "omission_cos_lt_0.80": "شباهت وزن‌ها پس از حذف یک چرخه کمتر از ۰٫۸۰",
        "common_VAF_lt_90": "بازسازی کل کمتر از ۹۰٪",
        "local_VAF_lt_75": "بازسازی حداقل یک عضله کمتر از ۷۵٪",
    }
    return "، ".join(labels.get(key, en(key)) for key in message.split(" | "))


def pval(v):
    if v < 0.001:
        return '<bdi dir="ltr">&lt; ۰٫۰۰۱</bdi>'
    return fa(v, 3)


def grid(headers, rows):
    return (
        '<div class="wrap"><table><thead><tr>'
        + "".join(f"<th>{s}</th>" for s in headers)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{s}</td>" for s in r) + "</tr>" for r in rows)
        + "</tbody></table></div>"
    )


def label(b):
    if b == "Full":
        return "پهن‌باند"
    return en(BAND_LABELS[b])


CSS = """
*{box-sizing:border-box}body{margin:0;background:#f4f7f8;color:#173145;font-family:Tahoma,"Noto Sans Arabic",Arial,sans-serif;line-height:2.04;font-size:16px}main{max-width:1120px;margin:auto;padding:3rem 4vw 5rem;background:white}
h1{font-size:clamp(1.7rem,4vw,2.4rem);line-height:1.55;letter-spacing:-.03em;margin:.45rem 0 .8rem;color:#122d42}h2{font-size:1.3rem;color:#075d73;border-bottom:1px solid #cbdce0;margin:2.3rem 0 .7rem;padding-bottom:.3rem}h3{font-size:1.05rem}
p{margin:.65rem 0}.top{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:.5rem;color:#087085;font-weight:bold;font-size:.92rem}
bdi[lang=en],code{font-family:Arial,sans-serif}bdi{white-space:nowrap}small,figcaption,.note{color:#4d6572;font-size:.9rem}figcaption{text-align:center}figure{margin:1.5rem 0}img{display:block;width:100%;height:auto}
.wrap{overflow-x:auto}table{font-size:.92rem;text-align:right;border-collapse:collapse;width:100%;min-width:410px;margin:1rem 0}th{background:#163d53;color:white;padding:.5rem .7rem;line-height:1.8}td{border-bottom:1px solid #dae3e6;padding:.44rem .7rem}tr:nth-child(even){background:#f1f6f6}
strong{color:#0b576a}.warn{color:#963816}summary{cursor:pointer;color:#075d73;padding:.4rem 0}details{margin:.8rem 0}ul{margin:.5rem 0}a{color:#075d73}footer{border-top:1px solid #dae3e6;margin-top:2rem;padding:1rem 0}
@media(max-width:620px){body{font-size:15px}main{padding-top:1.2rem}td,th{padding:.45rem}}
@media print{body,main{padding:0;background:#fff;font-size:10pt}h2,h3{break-after:avoid}figure,table,tr{break-inside:avoid}img{max-height:230mm;object-fit:contain}.wrap{overflow:visible}th{color:#123;background:white}details{display:none}}
"""


def report(res, out, cfg, meta, audit):
    rows = res.rows
    paired = len(res.conditions) == 2
    n = len(res.ids)
    nt = sum(len(v) for v in res.features.values())
    html = []
    add = html.append

    def heading(s):
        add(f"<h2>{s}</h2>")

    def para(s, cl=""):
        add(f'<p class="{cl}">{s}</p>')

    def fig(name, caption):
        p = out / "figures" / (name + ".svg")
        if not p.exists():
            return
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        add(
            f'<figure><img alt="{escape(name)}" src="data:image/svg+xml;base64,{b64}"><figcaption>{caption}</figcaption></figure>'
        )

    title = (
        "مقایسهٔ سینرژی‌های عضلانی پیش و پس از خستگی" if paired else "تحلیل یک ثبت از پای غالب در دویدن"
    )
    add(
        f'<!doctype html><html lang="fa" dir="rtl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{CSS}</style></head><body><main>'
    )
    add(
        f'<div class="top"><span>دویدن و خستگی</span><span dir="ltr">WPT–NMF &nbsp; {escape(meta["version"])}</span></div>'
    )
    add(f"<h1>{title}</h1>")
    if paired:
        para(
            f"در این اجرا {fa(n)} جفت کامل، {fa(2 * n)} ثبت و {fa(nt)} چرخه وارد تحلیل شدند. هر دونده در هر وضعیت یک مشاهده دارد. تمام اختلاف‌ها به صورت پس‌آزمون منهای پیش‌آزمون گزارش می‌شوند."
        )
        if meta.get("incomplete_pairs"):
            para(
                f"{fa(meta['incomplete_pairs'])} شناسهٔ فاقد جفت در تحلیل وارد نشد. جزئیات در {en('pairs_audit.csv')} آمده است.",
                "warn",
            )
        if n < 2:
            para("فقط یک جفت موجود است. نتایج توصیفی هستند و آزمون گروهی اجرا نشده است.", "warn")
    else:
        c = "پس‌آزمون" if res.conditions[0] == "Post" else "پیش‌آزمون"
        para(
            f"<strong>یک {c} و {fa(nt)} چرخه از یک دونده.</strong> این خروجی برای بررسی روش و کیفیت ثبت است. از این فایل به‌تنهایی نمی‌توان تغییر مرتبط با خستگی یا نتیجهٔ گروه را برآورد کرد."
        )
        para(
            "مقیاس دامنه از همین فایل محاسبه شده است. هنگام تحلیل جفتی، مرجع مشترک از هر دو وضعیت همان دونده به دست می‌آید و مقادیر می‌توانند تغییر کنند.",
            "note",
        )
    if meta["excluded_cycles"]:
        para(
            f"{fa(meta['excluded_cycles'])} شیت از تحلیل کنار گذاشته شد. دلیل هر مورد در {en('cycle_audit.csv')} ثبت شده است.",
            "warn",
        )
    audit_notes = [e for e in audit if e.get("status") == "included" and e.get("note")]
    if audit_notes:
        para(
            f"برای {fa(len(audit_notes))} چرخهٔ واردشده، هشدار کنترل سیگنال ثبت شده است. توضیحات هر شیت را در {en('cycle_audit.csv')} ببینید.",
            "warn",
        )
    if res.quality:
        add(
            '<details open><summary>موارد نیازمند بررسی</summary><ul dir="ltr">'
            + "".join("<li>" + escape(w) + "</li>" for w in res.quality[:20])
            + "</ul></details>"
        )
    heading("تعداد سینرژی‌ها")
    para(
        "برای هر باند و هر ثبت، کمترین تعداد مؤلفه‌ای انتخاب شد که مجموع مربعات خطای بازسازی را به حداکثر ۱۰٪ مجموع مربعات ورودی مدل برساند. این معیار به نحوهٔ پردازش و آستانهٔ انتخاب وابسته است."
    )
    if "primary_k90" in rows:
        vals = []
        for r in rows["primary_k90"]:
            vals.append(
                [
                    label(r["band"]),
                    fa(r["pre_mean"], 2),
                    fa(r["post_mean"], 2),
                    fa(r["delta_mean"], 2),
                    fa(r["delta_ci95_low"], 2) + " تا " + fa(r["delta_ci95_high"], 2),
                    pval(r["p_exact"]),
                    pval(r["p_holm"]),
                ]
            )
        add(
            grid(
                [
                    "باند",
                    "میانگین پیش",
                    "میانگین پس",
                    "اختلاف",
                    "فاصلهٔ اطمینان ۹۵٪",
                    "p خام",
                    "p هولم",
                ],
                vals,
            )
        )
        para(
            "آزمون دوطرفهٔ دقیق با تغییر علامت اختلاف هر دونده اجرا شد. تصحیح هولم چهار باند را در بر می‌گیرد. فاصله‌ها از بازنمونه‌گیری جفت‌ها به دست آمده‌اند و برای هر باند جداگانه‌اند. شمار افزایش، کاهش و تساوی و آزمون علامت در جدول اصلی ذخیره شده است.",
            "note",
        )
    if cfg.common_k is not None:
        para(
            f"رتبهٔ مقایسه برای همهٔ مدل‌ها به صورت دستی {fa(cfg.common_k)} تعیین شد. تعداد مؤلفه‌های فردی جداگانه محاسبه شده است.",
            "note",
        )
    elif cfg.rank_rule == "coverage":
        para(
            "برای نمایش وزن‌ها و منحنی‌ها، کوچک‌ترین رتبه‌ای انتخاب شد که در دست‌کم ۹۰٪ ثبت‌ها، هم بازسازی کل حداقل ۹۰٪ و هم بازسازی تک‌تک کانال‌ها دست‌کم ۷۵٪ بود. تعداد مؤلفه‌های فردی با معیار ۹۰٪ کل تعیین شد.",
            "note",
        )
    else:
        para(
            "رتبهٔ نمایش از مُد تعداد مؤلفه‌های فردی همان باند در همهٔ ثبت‌ها انتخاب شد. در تساوی، رتبهٔ کوچک‌تر به کار رفت.",
            "note",
        )
    if paired:
        fig("paired_counts", "هر خط وضعیت پیش و پس را متصل می‌کند. عدد کنار نقطه تعداد دوندگان است.")
        vals = [
            [
                label(r["band"]),
                fa(r["common_k"]),
                fa(r["records_at_least_90"]),
                fa(r["records_passing_both"]),
                fa(r["n_records"]),
            ]
            for r in rows["rank_summary"]
        ]
        add(grid(["مدل", "رتبهٔ مقایسه", "بازسازی کل حداقل ۹۰٪", "هر دو معیار", "کل ثبت‌ها"], vals))
    else:
        vals = []
        for r in rows["model_order"]:
            tests = [
                d
                for d in rows.get("cycle_omission", [])
                if d["band"] == r["band"] and np.isfinite(d["projected_vaf_pct"])
            ]
            score = mean(v["projected_vaf_pct"] for v in tests) if tests else None
            vals.append(
                [
                    label(r["band"]),
                    fa(r["k90"]),
                    fa(r["vaf_at_k90"], 2),
                    fa(r["min_local_at_k90"], 2),
                    fa(r["k95_next_lt1"]),
                    fa(r["common_k"]),
                    fa(score, 2),
                ]
            )
        add(
            grid(
                [
                    "مدل",
                    "رتبه در ۹۰٪",
                    "بازسازی کل ٪",
                    "کمینهٔ عضله ٪",
                    "قاعدهٔ دوم",
                    "رتبهٔ نمایش",
                    "چرخهٔ کنارگذاشته ٪",
                ],
                vals,
            )
        )
        para(
            "دو ستون بازسازی در رتبهٔ فردی ۹۰٪ محاسبه شده‌اند. در قاعدهٔ دوم بازسازی حداقل ۹۵٪ و بهبود با افزودن یک مؤلفه کمتر از یک واحد درصد است. خانهٔ خالی به معنای برآورده نشدن قاعده یا نبود امکان محاسبه است. ستون آخر میانگین بازسازی چرخه‌های کنارگذاشته‌شده با رتبهٔ نمایش است.",
            "note",
        )
    fig("vaf", "رتبهٔ هشت سقف جبری برای هشت کانال است. این رتبه کاهش بُعد ایجاد نمی‌کند.")
    if "sensitivity_summary" in rows:
        heading("حساسیت تعداد سینرژی‌ها به تنظیمات")
        names = {
            "base": "تنظیم اصلی",
            "filter_20_450": "افزودن میان‌گذر ۲۰ تا ۴۵۰",
            "filter_20_400": "افزودن میان‌گذر ۲۰ تا ۴۰۰",
            "RMS_30": "پنجرهٔ ۳۰ میلی‌ثانیه",
            "RMS_70": "پنجرهٔ ۷۰ میلی‌ثانیه",
            "pooled_p95": "مرجع صدک ۹۵",
            "wavelet_sym8": "موجک " + en("sym8"),
            "notch_50": "فیلتر حذف ۵۰ هرتز",
            "offset_half": "تغییر مبدأ نمونه‌کاهی موجک",
        }
        field = "mean_Post_minus_Pre" if paired else res.conditions[0] + "_mean"
        data = {}
        for q in rows["sensitivity_summary"]:
            data.setdefault(q["variant"], {})[q["band"]] = q[field]
        para(
            (
                "هر خانه میانگین اختلاف تعداد مؤلفه‌ها در جفت‌هاست."
                if paired
                else "هر خانه تعداد مؤلفه‌های لازم برای بازسازی ۹۰٪ از همین ثبت است."
            )
            + " در هر ردیف پس از تنظیم اصلی، یک گزینه تغییر کرده است. از این جدول برای انتخاب نتیجه‌ای که معنادارتر است استفاده نکنید."
        )
        add(
            grid(
                ["تنظیم"] + [label(b) for b in BANDS],
                [[names[k]] + [fa(v[b], 2 if paired else 0) for b in BANDS] for k, v in data.items()],
            )
        )
    if "sensitivity_omissions" in rows:
        summary = []
        for b in BANDS:
            recs = [d for d in rows["sensitivity_omissions"] if d["band"] == b]
            base_keys = {(d["id"], d["condition"]) for d in recs}
            delta_keys = {(d["id"], d["condition"]) for d in recs if d["change"]}
            summary.append(
                [
                    label(b),
                    fa(len(base_keys)),
                    fa(len(delta_keys)),
                    fa(sum(d["change"] < 0 for d in recs)),
                    fa(sum(d["change"] == 0 for d in recs)),
                    fa(sum(d["change"] > 0 for d in recs)),
                ]
            )
        heading("اثر کنار گذاشتن هر چرخه بر تعداد سینرژی‌ها")
        para(
            "هر بار یک چرخه کنار گذاشته و تعداد مؤلفه‌ها دوباره با همان مرجع دامنه و آستانهٔ ۹۰٪ برآورد شد. ستون سوم تعداد ثبت‌هایی است که دست‌کم یک بار تغییر کرده‌اند. سه ستون آخر تعداد دفعات کاهش، ثبات یا افزایش نسبت به ثبت کامل را نشان می‌دهند. این دفعات مشاهده‌های آماری مستقل نیستند."
        )
        add(grid(["مدل", "تعداد ثبت‌ها", "ثبت با تغییر", "کاهش", "بدون تغییر", "افزایش"], summary))
        changed = [d for d in rows["sensitivity_omissions"] if d["change"]]
        if changed and not paired:
            para(
                "مواردی که برآورد تعداد را تغییر دادند، در جدول زیر آمده‌اند. این بررسی به‌تنهایی دلیل کافی برای حذف شیت نیست.",
                "note",
            )
            add(
                grid(
                    ["مدل", "شیت کنارگذاشته‌شده", "تعداد اولیه", "تعداد پس از حذف", "بازسازی جدید ٪"],
                    [
                        [
                            label(d["band"]),
                            en(d["omitted_sheet"]),
                            fa(d["k90_full"]),
                            fa(d["k90_retained"]),
                            fa(d["vaf_retained"], 2),
                        ]
                        for d in changed
                    ],
                )
            )
    direct = [
        row for row in rows.get("secondary_scalars", []) if row["metric"] == "k90_band_contrast"
    ]
    if direct:
        heading("آیا تغییر تعداد مؤلفه‌ها بین باندها تفاوت دارد؟")
        para(
            f"برای هر دونده تغییر پس از خستگی در دو باند از هم کم شد. برای نمونه، {en('B2−B1')} برابر تغییر در باند دوم منهای تغییر در باند اول است. هر شش مقایسه در خانوادهٔ اکتشافی تعدیل شدند. شمارهٔ باندها به ترتیب صعودی فرکانس است."
        )
        add(
            grid(
                ["باندها", "تفاوت تغییرات", "فاصلهٔ اطمینان ۹۵٪", "p تعدیل‌شده"],
                [
                    [
                        en(r["band"]),
                        fa(r["delta_mean"], 2),
                        fa(r["delta_ci95_low"], 2) + " تا " + fa(r["delta_ci95_high"], 2),
                        pval(r["p_max"]),
                    ]
                    for r in direct
                ],
            )
        )
    heading("وزن عضلات و فعال‌سازی")
    para(
        "ستون‌های سمت چپ هر پنل، وزن نسبی عضلات را در یک مؤلفه نشان می‌دهند. منحنی سمت راست تغییر ضریب فعال‌سازی همان مؤلفه را در چرخه نشان می‌دهد. شمارهٔ مؤلفه فقط در همان باند معنا دارد. ارتفاع منحنی را با درصد انقباض بیشینه یکسان نگیرید."
    )
    if paired and n > 1:
        para(
            "رنگ آبی برای پیش‌آزمون و نارنجی برای پس‌آزمون است. نوارها و میله‌های خطا یک انحراف معیار بین دوندگان را نشان می‌دهند. ستاره بالای وزن یا علامت روی منحنی به معنای مقدار احتمال تعدیل‌شدهٔ کمتر از ۰٫۰۵ در خانوادهٔ اکتشافی است. اختلاف در یک باند به‌تنهایی شاهد تفاوت اثر بین باندها نیست.",
            "note",
        )
    flags = [d for d in rows.get("match_quality", []) if d["review"]]
    if flags:
        para(
            f"در {fa(len(flags))} ردیف از جدول کنترل تطبیق، دست‌کم یک هشدار پایداری، کیفیت برازش یا تطبیق وجود دارد. این ردیف‌ها حذف نشده‌اند. پیش از تفسیر وزن‌ها، {en('match_quality.csv')} را بررسی کنید.",
            "warn",
        )
        if not paired:
            add(
                grid(
                    ["باند", "مؤلفه", "کمترین شباهت در حذف چرخه", "شرح بررسی"],
                    [
                        [
                            label(q["band"]),
                            en(q["synergy"]),
                            fa(q["min_omission_cos"], 3),
                            review_text(q["review"]),
                        ]
                        for q in flags
                    ],
                )
            )
    if paired and rows.get("stability_summary"):
        add(
            grid(
                [
                    "مدل",
                    "ثبت با هشدار",
                    "کل ثبت‌ها",
                    "میانهٔ شباهت جفت‌ها",
                    "تطبیق نزدیک",
                    "بازسازی چرخهٔ کنارگذاشته ٪",
                ],
                [
                    [
                        label(d["band"]),
                        fa(d["flagged_records"]),
                        fa(d["n_records"]),
                        fa(d["median_pair_cos"], 3),
                        fa(d["close_assignments"]),
                        fa(d["median_record_omission_vaf_pct"], 2),
                    ]
                    for d in rows["stability_summary"]
                ],
            )
        )
        para(
            "هر ثبت همان یک دونده در یک نوبت است. شباهت جفت‌ها از کسینوس وزن‌های متناظر به دست آمده است. تطبیق نزدیک یعنی با منع آن پیوند، مجموع شباهت‌ها کمتر از ۰٫۰۵ افت می‌کند. ستون آخر میانهٔ میانگین بازسازی چرخه‌های کنارگذاشته‌شده در ثبت‌هاست.",
            "note",
        )
    fig("synergies_Full", "تحلیل پهن‌باند از پوش کل سیگنال هر عضله انجام شد.")
    fig(
        "four_bands",
        "چهار تحلیل مستقل با مرزهای اسمی ۰، ۶۲٫۵، ۱۲۵، ۱۸۷٫۵ و ۲۵۰ هرتز. خط‌چین در وزن ۰٫۳۰ صرفاً نشانگر توصیفی است.",
    )
    for k in BANDS[1:]:
        if (out / "figures" / ("synergies_" + k + ".svg")).exists():
            add("<details><summary>نمای بزرگ باند " + label(k) + "</summary>")
            fig("synergies_" + k, "برازش مستقل در این باند")
            add("</details>")
    if rows.get("secondary_scalars"):
        heading("برآوردهای اکتشافی")
        para(
            "آزمون تعداد مؤلفه‌های پهن‌باند، شش مقایسهٔ بین باندها، وزن‌ها، شاخص‌های زمانی و همهٔ نقاط منحنی‌ها در یک خانواده با بیشینهٔ آماره و تغییر علامتِ مشترک درون هر دونده تعدیل شدند. فاصله‌های اطمینان، جداگانه و برای میانگین تغییر هستند. استنباط دربارهٔ وزن‌ها و منحنی‌ها به رتبه و تطبیق انتخاب‌شده وابسته است."
        )
        for b in BANDS:
            estimates = [d for d in rows["secondary_scalars"] if d["band"] == b]
            if not estimates:
                continue
            add("<details><summary>جدول " + label(b) + "</summary>")
            vals = []
            for d in estimates:
                metric = d["metric"]
                ch = d["channel"]
                name = (
                    en("W · " + cfg.plot_labels[int(ch[1:]) - 1])
                    if metric == "W"
                    else {
                        "k90": "تعداد مؤلفه‌ها",
                        "mean_C": "میانگین فعالیت",
                        "peak_C": "اوج فعالیت",
                        "above_half_pct": "درصد بالای نصف اوج",
                    }[metric]
                )
                vals.append(
                    [
                        en(d["synergy"]) if d["synergy"] else "—",
                        name,
                        fa(d["pre_mean"], 3),
                        fa(d["post_mean"], 3),
                        fa(d["delta_mean"], 3),
                        fa(d["delta_ci95_low"], 3) + " تا " + fa(d["delta_ci95_high"], 3),
                        pval(d["p_max"]),
                    ]
                )
            add(
                grid(
                    ["مؤلفه", "متغیر", "پیش", "پس", "تغییر", "فاصلهٔ اطمینان ۹۵٪", "p تعدیل‌شده"], vals
                )
            )
            add("</details>")
    heading("کنترل سیگنال و چرخه‌ها")
    ns = [r["samples"] for r in audit if r["status"] == "included"]
    para(
        f"طول چرخه‌ها از {fa(min(ns))} تا {fa(max(ns))} نمونه بود. طول پنجرهٔ ثبت با تقسیم تعداد نمونه‌ها بر نرخ نمونه‌برداری از {fa(1000 * min(ns) / cfg.sampling_hz, 1)} تا {fa(1000 * max(ns) / cfg.sampling_hz, 1)} میلی‌ثانیه به دست آمد."
    )
    if not meta["events_requested"]:
        para(
            "در نبود زمان اندازه‌گیری‌شدهٔ جدا شدن پنجه، فاز اتکا و نوسان جدا نشده‌اند. درصد چرخه از ابتدا تا انتهای هر شیت محاسبه شده است."
        )
    else:
        para(
            "زمان جدا شدن پنجه از فهرست رویدادها خوانده شد. اگر برای باندی رتبهٔ مقایسه تعیین شده باشد، میانگین ضرایب در هر فاز برای هر چرخه و هر ثبت جداگانه ذخیره شده است."
        )
    para(
        f"برای تحلیل از نرخ {fa(cfg.sampling_hz)} هرتز، موجک {en(cfg.wavelet)} در سطح {fa(cfg.level)} و پنجرهٔ مرکزی {fa(2 * cfg.half_window + 1)} نمونه‌ای استفاده شد. مرجع دامنه برای هر عضله "
        + (
            "بیشینهٔ پوش پهن‌باند است."
            if cfg.normalization == "shared_peak"
            else "صدک ۹۵ پوش پهن‌باند در چرخه‌های هم‌طول‌شده است."
        )
    )
    para(
        (
            "میان‌گذر نرم‌افزاری دیگری اعمال نشد."
            if cfg.bandpass_hz is None
            else f"میان‌گذر {fa(cfg.bandpass_hz[0])} تا {fa(cfg.bandpass_hz[1])} هرتز اعمال شد."
        )
        + (
            " فیلتر حذف برق شهر فعال نبود."
            if cfg.notch_hz is None
            else f" فیلتر حذف {fa(cfg.notch_hz)} هرتز اعمال شد."
        )
        + " از روی شکل طیف نمی‌توان فیلتر دستگاه را به‌طور قطعی تعیین کرد."
    )
    if "unconfirmed" in cfg.input_note.lower():
        para(
            "وجود فیلتر قبلی ۲۰ تا ۴۵۰ هرتز هنوز تأیید نشده است. تنظیم واقعی دستگاه و نرم‌افزار خروجی را پیش از گزارش کنترل کنید.",
            "warn",
        )
    if not paired:
        spectra = rows["spectra_record"]
        vals = [
            [
                en(x["channel"]),
                en(x["label"]),
                en(x["reported_name"]),
                fa(y["MDF_20_450_Hz"], 1),
                fa(y["fraction_20_250_of_20_450_pct"], 1),
            ]
            for x, y in zip(rows["channels"], spectra)
        ]
        add(
            grid(
                ["کانال", "نماد", "عنوان عضله", "فرکانس میانه به هرتز", "سهم توان تا ۲۵۰ هرتز ٪"],
                vals,
            )
        )
        para(
            "میانگین شاخص‌های طیفی چرخه‌ها با روش ولچ محاسبه شده است. سهم توان برابر نسبت توان ۲۰ تا ۲۵۰ به توان ۲۰ تا ۴۵۰ هرتز است.",
            "note",
        )
    else:
        add(
            grid(
                ["کانال", "نماد", "عنوان عضله"],
                [
                    [en(x["channel"]), en(x["label"]), en(x["reported_name"])]
                    for x in rows["channels"]
                ],
            )
        )
    if cfg.muscle_names[2] == "Extensors of the ankle":
        para(
            "عنوان کانال سوم نام یک گروه است. برای نسبت دادن آن به یک عضلهٔ مشخص، محل الکترود را کنترل کنید.",
            "note",
        )
    fig(
        "packet_response",
        "سهم نظری انرژی هر فرکانس در بسته‌های موجک. این منحنی‌ها پاسخ بانک فیلتر را نشان می‌دهند و مستقل از دامنهٔ سیگنال ثبت‌شده هستند.",
    )
    fig(
        "spectrum",
        "طیف‌ها به بیشینهٔ توان طیفی هر ثبت مقیاس شده‌اند. ناحیهٔ رنگی چهار باند اسمی را نشان می‌دهد.",
    )
    for c in res.conditions:
        fig("rms_map_" + c, "میانگین دامنهٔ مؤثر نرمال‌شده در هر بسته در طول چرخه")
    fig("rms_map_Post_minus_Pre", "اختلاف میانگین دامنهٔ مؤثر نرمال‌شده بین پس‌آزمون و پیش‌آزمون")
    para(
        "با توجه به برش چرخه‌ها، ابتدا و انتهای هر شیت می‌توانند از بازتاب مرزی تأثیر بگیرند. فیلترهای موجک در فرکانس‌های مجاور هم‌پوشانی دارند. پایداری مؤلفه‌ها را در کنار نتایج هر باند بررسی کنید.",
        "note",
    )
    heading("راهنمای فایل‌های همراه")
    links = [
        ("model_order", "تعداد مؤلفه‌ها و بازسازی هر ثبت"),
        ("primary_k90", "آزمون اصلی جفتی چهار باند"),
        ("secondary_scalars", "مقایسهٔ اکتشافی وزن‌ها و شاخص‌های زمانی"),
        ("secondary_profiles", "مقایسهٔ اکتشافی منحنی‌ها"),
        ("weights_W", "وزن عضلات"),
        ("activation_C", "منحنی‌های زمانی هر دونده"),
        ("match_quality", "کیفیت تطبیق و پایداری"),
        ("sensitivity_omissions", "اثر کنار گذاشتن هر چرخه بر تعداد مؤلفه‌ها"),
        ("stability_summary", "خلاصهٔ پایداری و تطبیق هر باند"),
        ("event_record_C", "خلاصهٔ فازهای هر ثبت بر اساس رویداد ارسالی"),
        ("cycle_omission", "پایداری با کنار گذاشتن یک چرخه"),
        ("vaf_curve", "برازش رتبه‌های یک تا هشت"),
        ("spectra_record", "توان و شاخص‌های طیفی"),
    ]
    add(
        grid(
            ["فایل در پوشهٔ خروجی", "محتوا"],
            [[en(k + ".csv"), name] for k, name in links if k in rows and rows[k]],
        )
    )
    add(
        "<footer><small>مقادیر عددی کامل در پوشهٔ خروجی همان اجرا ذخیره شده‌اند. تنظیمات و نسخه‌های نرم‌افزار در "
        + en("run.json")
        + " قرار دارند. بیشتر بودن تعداد مؤلفه‌ها به تنهایی افزایش یا کاهش کارایی عصبی را اثبات نمی‌کند.</small></footer></main></body></html>"
    )
    (out / "report.html").write_text("\n".join(html), encoding="utf-8")
