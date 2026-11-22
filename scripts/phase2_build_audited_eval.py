"""Build data/curated/researcher_audited_eval.jsonl from eval_candidates_50.jsonl.

All 50 plain-language references and audit notes were authored directly after
reading each held-out test-split OpenI report. These are researcher-audited
references for reproducible evaluation, NOT board-certified radiologist labels.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.weak_supervision import (
    compute_avg_sentence_length,
    compute_flesch_reading_ease,
)


AUDITED_SUMMARIES: dict[str, tuple[str, str]] = {
    "340": (
        "Your heart is moderately enlarged, while the outline of the central chest space is unchanged. Curved dense lines over the heart likely represent coronary artery stents. Part of the breathing muscle beneath the lungs bulges slightly upward (diaphragm eventration). There is no localized lung fluid or infection, no definite fluid around the lungs, and no sign of fluid buildup inside the lungs.",
        "Preserved moderate cardiomegaly, stent suggestion uncertainty, eventration, and three pertinent negatives.",
    ),
    "1952": (
        "The windpipe is centered, and the outline of your heart and central chest structures looks normal. Your lungs did not expand fully during the scan, causing small areas of partial collapse at the bottom of both lungs and crowded airway and blood vessel lines. There is a cloudy area in the lower right lung that may represent a localized infection or partial lung collapse. There is no fluid around the lungs, no collapsed lung, and no sudden bone injury.",
        "Preserved right lower lobe uncertainty ('may represent infiltrate versus atelectasis'), low lung volumes, and pertinent negatives.",
    ),
    "867": (
        "Your heart size is near the upper end of normal (borderline). There is mild curving and widening of the main chest artery and a mild curve of the spine. The lungs show flattened breathing muscles, brighter lung tops that may suggest emphysema, irregular supportive lung lines (more on the right than left), a prominent fat pad on the left side of the heart, and a previously placed heart septal closure device. Fullness near both lung roots and an abnormal interstitial lung pattern could fit chronic lung changes, uneven fluid buildup, inflammation, infection, or swollen lymph nodes, so your doctor should correlate this with symptoms and prior scans. There is no localized lung consolidation and no definite fluid around the lungs.",
        "Preserved borderline heart size, differential diagnosis uncertainty, emphysema suggestion, device, and pertinent negatives.",
    ),
    "434": (
        "Metal wires from prior chest surgery look intact. Your heart size is borderline, and there is calcium buildup in the main chest artery along with unchanged calcified lymph nodes in the central chest. Your lungs are over-expanded with flattened breathing muscles, and there are wear-and-tear changes in the spine. There is no localized lung consolidation, fluid around the lungs, or collapsed lung, and no sudden chest problem.",
        "Preserved borderline heart size, sternotomy wires, hyperexpansion, spine degeneration, and acute negatives.",
    ),
    "3468": (
        "Your heart size is at the upper end of normal, and there is calcium buildup in the main chest artery. The lungs remain over-expanded, which fits emphysema. Unchanged cloudy areas at the tops of both lungs are likely scar tissue, though scarring is noted as possible. There is no localized lung consolidation, no significant fluid around the lungs, no collapsed lung, and there are mild wear-and-tear changes in the spine.",
        "Preserved upper-normal heart size, emphysema, possible biapical scarring hedge, mild spine changes, and negatives.",
    ),
    "1702": (
        "Your visible chest bones and soft tissues look normal, and the blood vessels near the lung roots are normal. Your heart size shows borderline enlargement. There is no localized lung consolidation, fluid around the lungs, or collapsed lung, and no sudden heart or lung problem.",
        "Preserved borderline cardiomegaly alongside normal bone, soft tissue, and acute cardiopulmonary negatives.",
    ),
    "1991": (
        "Your heart is normal in size and the central chest space is unchanged. The lungs are under-inflated (low air volume), with streaky cloudy areas mostly at the bottom of the left lung that are likely related to scar tissue and small areas of partial lung collapse. A definite lung infection is considered less likely but cannot be completely ruled out. There is mild congestion of the central lung blood vessels with crowded markings, and no large fluid collection around the lungs.",
        "Preserved 'not entirely excluded' infiltrate uncertainty, mild vascular congestion, and 'no large effusion' qualifier.",
    ),
    "3435": (
        "Your heart is enlarged, but there is no fluid buildup inside the lungs, no collapsed lung, and no fluid around the lungs. The lungs are evenly filled with air and clear of infection or consolidation. There is an S-shaped sideways curve of the upper and middle spine. An incidental calcified spot measuring about 3.8 cm in the upper left abdomen may be a benign spleen cyst that cannot be fully assessed on this chest X-ray; a blood vessel bulge is also possible though thought less likely.",
        "Preserved definite cardiomegaly, scoliosis, negative pulmonary edema/PTX/effusion, and dual abdominal uncertainty.",
    ),
    "3990": (
        "There is a fibrous and nodular patch of fluid or infection in the upper right lung with a possible small cavity, raising the possibility of tuberculosis. Your heart size is normal, and the rest of the lungs appear clear.",
        "Preserved 'possible tuberculosis' and 'possible cavity' uncertainty along with right upper lobe localization.",
    ),
    "2100": (
        "Your heart size and central chest outline look normal, and there is calcium buildup in the main chest artery. There is no localized lung consolidation, fluid around the lungs, collapsed lung, sudden bone injury, or sudden heart or lung problem. A questionable thin-walled spot in the lower right lung was seen on only one view and may simply be an imaging artifact.",
        "Preserved questionable RLL lesion / artifact uncertainty and all pertinent cardiopulmonary/bone negatives.",
    ),
    "2736": (
        "There are expected signs of prior back spine fusion surgery and prior open-chest surgery, with the heart device and wires in an unchanged, stable position. Your heart and central chest size are normal, and your lungs look clear.",
        "Preserved surgical history, stable cardiac device/leads, normal heart size, and clear lungs.",
    ),
    "2430": (
        "Your heart size and lung blood vessels look normal, and the lungs show no localized infection, fluid around the lungs, or collapsed lung. The upper and middle spine shows reduced bone density, vertebral shape changes, wear-and-tear changes, and a sideways curve (scoliosis), and there is a small healed calcified spot in the upper left lung. A small round spot (nodule) in the middle right lung matches one seen on your prior CT scan. Other nodules from that prior CT are not visible here either because they resolved or cannot be seen on a standard X-ray, so a follow-up chest CT would be needed to check them.",
        "Preserved RML nodule match, prior CT non-visibility uncertainty, spine findings, LUL granuloma, and negatives.",
    ),
    "1215": (
        "Your lungs and the spaces around them show no sudden problem, and your heart size and lung blood vessels look normal. Tubing seen in the upper left abdomen on the side view suggests a prior stomach banding procedure.",
        "Preserved normal cardiopulmonary findings and suggested gastric banding device appearance.",
    ),
    "2223": (
        "On a limited-technique chest view, your heart size is normal, your lungs are clear, and there is no sudden heart or lung problem. Views of your right elbow and forearm show normal soft tissues and no sudden bone break, dislocation, or joint fluid. Views of your left ankle show wear-and-tear changes in the midfoot and a small heel bone spur, with an intact ankle joint and no sudden bone break or dislocation.",
        "Preserved multi-region exam (chest, right elbow/forearm, left ankle) including technique limitation and chronic ankle findings.",
    ),
    "1071": (
        "Your heart size and lung blood vessels are normal, though you were slightly turned during the X-ray. There is no localized lung consolidation, collapsed lung, or fluid around the lungs. There are mild wear-and-tear changes in the upper and middle spine, no shifted broken bones, and no sudden heart or lung problems.",
        "Preserved mild thoracic spine degeneration, patient rotation note, and pertinent negatives.",
    ),
    "2606": (
        "There are unchanged prominent supportive markings in the lungs, an unchanged winding and slightly widened main chest artery with calcium deposits, and an unchanged moderate-sized hiatal hernia where part of the stomach sits slightly upward near the heart. Your upper spine shows unchanged pronounced forward rounding (kyphosis), flattened wedge-shaped spine bones, and widespread reduced bone density. There is no fluid around the lungs, localized lung infection, or collapsed lung, and no sudden lung disease.",
        "Preserved stable moderate hiatal hernia, aortic tortuosity/calcification, severe kyphosis/wedge deformities, and negatives.",
    ),
    "925": (
        "Your heart is enlarged, and there are increased supportive lung markings with new fluid buildup inside the lungs (pulmonary edema) on top of long-standing interstitial lung changes. There is no fluid around the lungs and no collapsed lung, and there are wear-and-tear changes in the upper and middle spine.",
        "Preserved cardiomegaly, superimposed pulmonary edema on chronic interstitial changes, spine degeneration, and negatives.",
    ),
    "3518": (
        "Your heart and central chest outlines look normal. Your lungs are clear without any localized cloudy patch, large fluid collection around the lungs, or collapsed lung. Visible chest structures are intact, with wear-and-tear bone spurs along the upper and middle spine and no sudden heart or lung problem.",
        "Preserved degenerative thoracic spine osteophytes alongside normal cardiopulmonary and bone negatives.",
    ),
    "2901": (
        "There is a minimal thin band of partial lung collapse in the upper right lung. Your heart size is at the upper end of normal, and there are wear-and-tear bone spurs along the upper and middle spine.",
        "Preserved minimal RUL platelike atelectasis, upper-normal heart size, and spine osteophytes.",
    ),
    "400": (
        "Both lungs look clear with no localized consolidation, collapsed lung, or fluid around the lungs. There is an unchanged small healed calcified spot at the bottom of the right lung. Your heart and central chest outline are normal, visible chest bones show no sudden injury, and there is no sudden heart or lung problem.",
        "Preserved stable small right basilar calcified granuloma and complete pertinent negatives.",
    ),
    "3250": (
        "Your lungs look fairly clear, your heart size is normal, and there is no definite lung infection. There is a widened curve of the main chest artery, a moderate-sized hiatal hernia (part of the stomach pushing slightly upward), and bone spurs with ligament bone-bridging (DISH) along the upper and middle spine.",
        "Preserved moderate hiatal hernia, unfolded aorta, T-spine osteophytes/DISH, and negative definite pneumonia.",
    ),
    "2983": (
        "Your heart and central chest outline are normal, and there is no localized lung consolidation, collapsed lung, or large fluid around the lungs. There is scar tissue in the lower right lung and small healed spots (granulomas), with no sudden bone, heart, or lung abnormalities.",
        "Preserved RLL scarring, granulomas, 'no large pleural effusion' qualifier, and normal cardiopulmonary/bone negatives.",
    ),
    "1244": (
        "Previously noted post-surgical positioning of part of the colon behind the central chest remains unchanged. There are increased cloudy areas at the bottom of both lungs, more on the left side than the right. There is no collapsed lung or large fluid collection around the lungs.",
        "Preserved asymmetric bibasilar airspace opacities (left > right), stable colonic interposition, and negatives.",
    ),
    "1898": (
        "Your main chest artery, heart tip, and stomach are in their normal left-sided position, and your heart is markedly enlarged. Central lung blood vessels look normal, while there are increased supportive tissue lines at the bottom of both lungs that may represent fluid buildup inside the lungs (edema) or chronic interstitial lung changes. There is no localized airspace disease, fluid around the lungs, collapsed lung, or sudden bone problem.",
        "Preserved marked cardiomegaly, edema vs chronic interstitial uncertainty at lung bases, and pertinent negatives.",
    ),
    "1069": (
        "Your heart size is normal. The lungs are mildly over-expanded with flattened breathing muscles and crowded vessel and airway markings at the lung bottoms, which matches emphysema. There is no localized lung consolidation, fluid around the lungs, or collapsed lung, and no sudden abnormality.",
        "Preserved mild hyperexpansion/emphysema, normal heart size, and pertinent negatives.",
    ),
    "1372": (
        "Your heart size is normal, with mild fullness in the central chest space. There are mild cloudy markings at the bottom of both lungs that probably represent partial lung collapse (atelectasis). There is no collapsed lung or fluid around the lungs seen.",
        "Preserved mild mediastinal prominence and 'probably atelectasis' certainty qualifier.",
    ),
    "3177": (
        "Your lungs are clear, though over-expanded with extra air in a pattern matching long-term airflow limitation (COPD). Your heart and central chest look normal, there is no fluid around the lungs or collapsed lung, mild arthritis changes are present in the spine, and no sudden lung disease is seen.",
        "Preserved COPD-compatible hyperinflation, mild spine arthritis, clear lungs, and acute negatives.",
    ),
    "2817": (
        "The side view is partly limited by arm position. Your heart, central chest outline, and lung blood vessels look normal, and visible chest bones look intact. There are long-standing coarse supportive markings in the lungs and over-bright lung tops consistent with emphysema. An outer cloudy area along the right middle lung likely represents scarring or a small pocket of trapped fluid or lining thickening, while there is otherwise no localized lung consolidation, collapsed lung, or free fluid around the lungs, and no sudden heart or lung problem.",
        "Preserved arm obscuration limitation, emphysema, right mid-lung scar vs small loculated fluid uncertainty, and negatives.",
    ),
    "124": (
        "There is a large collection of fluid around the left lung leaving very little expanded lung space on the left, along with a small fluid collection around the right lung. The right lung shows crowded airway and vessel markings with hazy vessel outlines that may be caused by crowding, infection patches, or fluid buildup inside the lung. Heart size cannot be reliably measured because surrounding fluid hides its outline.",
        "Preserved large left vs small right pleural effusion severity contrast, right lung differential uncertainty, and limited heart assessment.",
    ),
    "1767": (
        "Your heart and central chest outline look normal, and there is a small healed calcified spot (granuloma) in the lower right lung. There is no localized lung consolidation, collapsed lung, large fluid around the lungs, sudden bone problem, or sudden heart or lung abnormality.",
        "Preserved RLL calcified granuloma and complete pertinent negatives.",
    ),
    "1733": (
        "Lung details are partly softened by body build and overlapping soft tissue. A cloudy area at the bottom of the left lung is seen again, matching some fluid around the lung and nearby partial lung collapse, with the fluid appearing slightly smaller than before. The right lung is unchanged and mostly clear, with no new sudden changes since your prior chest X-ray.",
        "Preserved body-habitus limitation, improving/smaller left effusion + adjacent atelectasis, clear right lung, and no new acute change.",
    ),
    "1732": (
        "Your heart and central chest outline are normal, soft tissues are normal, and your lungs look clear. There is no localized lung consolidation, collapsed lung, or fluid around the lungs, and no sudden heart or lung problem.",
        "Preserved normal cardiopulmonary and soft tissue findings.",
    ),
    "2952": (
        "Your heart outline and lung blood vessels are normal in size. The lungs are mildly under-inflated (not completely filled with air) but otherwise clear of localized infection or fluid, collapsed lung, or fluid around the lungs. There are no sudden bone, heart, or lung problems.",
        "Preserved mild hypoinflation alongside negative airspace disease, PTX, effusion, and bone findings.",
    ),
    "1381": (
        "Your heart and central chest outline are normal in size and shape, and chest bones are normal for your age. Your lungs are normally inflated with no localized airspace disease, fluid around the lungs, or collapsed lung, and no sudden heart or lung problem.",
        "Preserved normal cardiopulmonary, inflation, and age-appropriate osseous findings.",
    ),
    "1360": (
        "There are cloudy areas at the bottoms of both lungs representing partial lung collapse (bibasilar atelectasis). Your heart size is at the upper end of normal. There is no collapsed lung and no lung infection (pneumonia).",
        "Preserved bibasilar atelectasis, upper-normal heart size, and negative PTX/pneumonia.",
    ),
    "1144": (
        "Your heart outline, central chest, and lung blood vessels are normal in size. The lungs are clear with no localized airspace disease, collapsed lung, or fluid around the lungs, and there are no sudden bone, heart, or lung problems.",
        "Preserved complete normal chest examination and pertinent negatives.",
    ),
    "282": (
        "Your central chest outline and heart size are normal. There is no localized lung consolidation, collapsed lung, or fluid around the lungs, and no sudden heart or lung problem.",
        "Preserved normal heart/mediastinum and pertinent negatives.",
    ),
    "459": (
        "Your heart and central chest outlines are normal, and your lungs are well-inflated and clear. There is no localized consolidation, collapsed lung, fluid around the lungs, sudden bone abnormality, or dense foreign object seen, making this a negative chest exam with no sudden heart or lung problem.",
        "Preserved normal findings plus explicit negative foreign body statement.",
    ),
    "3676": (
        "Your heart and central chest border looks irregular because of widespread chronic lung scarring in both lungs, and your main chest artery has a winding course. There is a calcified lymph node near the left lung root, and widespread supportive lung markings in both lungs match known lung fibrosis, mostly sparing the very tops of both lungs. There is no localized lung consolidation, collapsed lung, or fluid around the lungs, and the upper and middle spine looks intact.",
        "Preserved bilateral pulmonary fibrosis with apical sparing, irregular cardiac border, tortuous aorta, calcified hilar node, and negatives.",
    ),
    "3905": (
        "Your heart is enlarged, which is unchanged compared with your previous exam. The central chest space and remaining chest structures look normal, and there is no fluid around the lungs, collapsed lung, or localized airspace disease, with no sudden heart or lung problem.",
        "Preserved stable cardiomegaly without acute cardiopulmonary abnormality.",
    ),
    "1533": (
        "This is a normal chest X-ray: your lungs look clear, your heart and central chest outline are normal, and there is no fluid around the lungs.",
        "Preserved clear lungs, normal cardiomediastinal silhouette, and negative pleural effusion.",
    ),
    "76": (
        "There appears to be scar tissue in the lower front part of the upper left lung (lingula). Your lungs are otherwise clear with no fluid around the lungs or collapsed lungs, and your heart and central chest look normal in size and shape.",
        "Preserved apparent lingular scarring and otherwise unremarkable chest findings.",
    ),
    "1323": (
        "Your heart size and central chest outline are normal, visible chest structures are intact, and your lungs look clear. There is no collapsed lung or fluid around the lungs, and no sudden heart or lung problem.",
        "Preserved normal cardiopulmonary and bony findings.",
    ),
    "3731": (
        "This is a negative (normal) chest X-ray: your lungs are clear, your heart and central chest look normal, and there is no fluid around the lungs or collapsed lung.",
        "Preserved clear lungs, normal heart/mediastinum, and negative effusion/PTX.",
    ),
    "1523": (
        "Your heart size, central chest outline, and lung blood vessels are normal. There are no lung infection or fluid patches, no fluid around the lungs, no collapsed lung, and no sudden heart or lung process.",
        "Preserved normal cardiovascular structures and pertinent negatives.",
    ),
    "3418": (
        "There are prominent supportive airway and tissue markings in the lungs, which may represent small-airway inflammation (bronchiolitis). Your heart size is normal, and there is no localized consolidation, suspicious cloudy area, fluid around the lungs, or collapsed lung.",
        "Preserved prominent interstitial markings / bronchiolitis mention alongside all negative acute findings.",
    ),
    "921": (
        "Front and side chest views show normal heart size and shape, normal central chest outline, normal lung blood vessels, normal central airways, and good air filling in the lungs. There is no fluid around the lungs and no sudden heart, lung, or lung-lining disease.",
        "Preserved complete normal findings on both views and negative effusion/cardiopulmonary disease.",
    ),
    "71": (
        "Your heart size is at the upper end of normal. Your lungs look clear with no sign of an infection or fluid patch, no collapsed lung, and no fluid around the lungs, with no sudden heart or lung disease.",
        "Preserved upper-normal heart size, clear lungs, and acute negatives.",
    ),
    "2028": (
        "Your heart size is normal, and there is no localized airspace disease, collapsed lung, fluid around the lungs, or sudden heart or lung problem.",
        "Preserved normal heart size and pertinent cardiopulmonary negatives.",
    ),
    "1447": (
        "Your lungs are clear with no fluid around the lungs or collapsed lung, and your heart and central chest look normal. There are minor thread-like changes noted in the spine (matching a slight phrasing artifact in the original report), with no sudden lung disease.",
        "Preserved normal cardiopulmonary findings while handling source transcription artifact conservatively.",
    ),
}


def main() -> int:
    candidates_path = PROJECT_ROOT / "data" / "curated" / "eval_candidates_50.jsonl"
    out_path = PROJECT_ROOT / "data" / "curated" / "researcher_audited_eval.jsonl"

    candidates = [
        json.loads(line)
        for line in candidates_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(candidates) != 50:
        raise RuntimeError(f"Expected 50 candidates, found {len(candidates)}")

    audited_rows = []
    for rec in candidates:
        rid = rec["report_id"]
        if rid not in AUDITED_SUMMARIES:
            raise KeyError(f"Missing audited summary for report_id={rid}")
        summary_text, audit_notes = AUDITED_SUMMARIES[rid]
        updated = dict(rec)
        updated["weak_supervision_target_text"] = rec["target_text"]
        updated["target_text"] = summary_text
        updated["target_provenance"] = "researcher_audited_v1"
        updated["audit_notes"] = audit_notes
        updated["fre_target"] = compute_flesch_reading_ease(summary_text)
        updated["fre_delta"] = round(updated["fre_target"] - rec["fre_source"], 2)
        updated["avg_sent_len_target"] = compute_avg_sentence_length(summary_text)
        audited_rows.append(updated)

    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in audited_rows) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(audited_rows)} researcher-audited evaluation records to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
