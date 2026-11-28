"""Make a slide-ready table (PNG/SVG) from the same audited cases as the cost figure."""
from figure_no_service_ko import HEADS, OUT, metrics
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D


def main():
    family = next(name for name in ("Malgun Gothic", "Noto Sans CJK KR", "NanumGothic")
                  if any(f.name == name for f in plt.matplotlib.font_manager.fontManager.ttflist))
    plt.rcParams.update({"font.family": family, "svg.fonttype": "path", "figure.facecolor": "white"})
    fig = plt.figure(figsize=(14, 2.14))
    columns = [.012, .302, .475, .647, .813, .986]
    headers = ("공급한도 (MVA)", "기존 운전비 (원)", "경제운전 비용 (원)", "5일간 절감액 (원)",
               "ESS 방전량 (MWh)", r"TES 방냉량 (MWh$_{\mathrm{th}}$)")
    def line(y, color, width):
        fig.add_artist(Line2D([.009,.99],[y,y],transform=fig.transFigure,color=color,lw=width))
    def row(y, values, header=False):
        for j, (x,v) in enumerate(zip(columns,values)):
            fig.text(x,y,v,ha="left" if j==0 else "right",va="center",
                     size=12.5 if header else 13.5, weight="bold" if header or j==3 else "normal",
                     color="#222628")
    row(.872,headers,True)
    line(.738,"#ccd1d4",.9)
    for i,(h, (ref,econ,sav,ess,tes)) in enumerate(zip(HEADS,zip(*metrics()))):
        y=.619-i*.239
        row(y,(f"{h:g}", f"{ref:,.0f}", f"{econ:,.0f}", f"{sav:,.0f}",
               f"{ess:.3f}" if ess else "0", f"{tes:.2f}"))
        if i<2: line(y-.12,"#e4e7e8",.65)
    for ext in ("png","svg"):
        fig.savefig(OUT/f"no_flex_service_table_ko.{ext}",dpi=195)
    plt.close(fig)


if __name__ == "__main__":
    main()
