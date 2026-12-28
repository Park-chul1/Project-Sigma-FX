"""Write aggregate comparisons only. Print raw observations nowhere in the scorecard."""
import argparse
from pathlib import Path
import pandas as pd


def save(root,out):
    lines = ["# 일별 후보 전체 성적", "",
        "[연도별 선택](phase5.md) · [통계 검증](phase6.md) · [재현 절차](reproduce.md)", "",
        "표의 첫 행은 과제별 기준이다. RMSE는 bp이고 Brier와 QLIKE는 낮을수록 좋다. "
        "p는 수익률의 경우 MSE 차이, 나머지는 표에 표시한 손실 차이에 대한 양측 Holm 보정값이다. "
        "마지막 행은 전년도까지의 공개 자료로 매년 다시 선택한 성적이다.", ""]
    data = [pd.read_csv(root/(tag+"_20.csv")) for tag in ("history","check")]
    for kind,title,loss in [("return","수익률 · RMSE","rmse"),("direction","방향 · Brier","loss"),
                            ("variance","분산 · QLIKE","loss")]:
        lines.extend(["## "+title,"","| 코드 | 2019~25 | 우세 연도 | 보정 p | 2026 | 보정 p |",
                      "|---|---:|---:|---:|---:|---:|"])
        a,b=[d[d.kind.eq(kind)].set_index("model") for d in data]
        assert a.index.equals(b.index)
        for m,r in a.iterrows():
            h=b.loc[m]
            p,q,years=("—","—","—") if m==r.reference else (
                f"{r.holm:.4f}", f"{h.holm:.4f}", f"{r.years_better}/7")
            lines.append(f"| {m} | {r[loss]:.5f} | {years} | {p} | {h[loss]:.5f} | {q} |")
        lines.append("")
    lines.extend(["## 코드 읽는 법","",
        "- mean과 frequency는 공개된 과거 평균과 상승 빈도다. shrink는 756일 Ridge 예측의 25%를 반영하고 ar5는 5일 누적수익률만 쓴다.",
        "- cal은 정례 발표와 목·금요일 표시다. logit은 상승확률을 예측하는 로지스틱 회귀다.",
        "- ew의 숫자는 반감기다. rolling은 252일 평균 제곱수익률이고 fed는 EWMA에 정례 발표일 보정을 추가한다.",
        "- har는 일별 수익률 제곱의 다기간 이동평균을 사용하는 회귀다. har_us는 미국 시장 입력을, har_cal은 달력 입력을 더한다. full은 두 입력군을 모두 쓴다. blend는 full과 ew20의 분산을 절반씩 합친다.",
        "- 2026년 평가 기간은 1월 2일~12월 4일이다. 수익률·분산은 1,747건과 231건, 방향은 보합을 제외한 1,730건과 231건을 채점했다."])
    with out.open("x",encoding="utf8") as f:
        f.write("\n".join(lines)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    save(**vars(cli.parse_args()))
