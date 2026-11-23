#!/usr/bin/env python3
"""Generate CD diagram LaTeX from rank_results.json (Demšar CD style)."""
import json
import math

from paths import OUTPUT, result_file

Q_ALPHA = {3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850}
N_DATASETS = 11

# Six-method comparison.
LABELS = {
    "Tol-RS": "Tol-RS",
    "FR-IC": r"FR-IC$^\dag$",
    "Zhou-RS": "Zhou-RS",
    "FRFS": "FRFS",
    "COFRS": "COFRS",
    "Full": "Full",
}
CLS_METHODS = ["Tol-RS", "FR-IC", "Zhou-RS", "FRFS", "COFRS", "Full"]  # k=6
RED_METHODS = ["Tol-RS", "FR-IC", "Zhou-RS", "FRFS", "COFRS"]          # k=5


def _cls_panel(title, key):
    return {"title": title, "key": key, "methods": CLS_METHODS, "k": 6, "labels": LABELS}


PANELS = [
    {"title": r"$|R|$", "key": "both,reduct", "methods": RED_METHODS, "k": 5, "labels": LABELS},
    _cls_panel(r"$k$NN accuracy", "knn,accuracy"),
    _cls_panel("SVM accuracy", "svm,accuracy"),
    _cls_panel(r"$k$NN F1-score", "knn,f1"),
    _cls_panel(r"$k$NN G-mean", "knn,gmean"),
    _cls_panel("SVM F1-score", "svm,f1"),
    _cls_panel("SVM G-mean", "svm,gmean"),
    {"title": r"Runtime (s)", "key": "both,runtime", "methods": RED_METHODS, "k": 5, "labels": LABELS},
]

TABLE_ROWS = [
    (r"$|R|$", "both,reduct", RED_METHODS, False),
    (r"$k$NN Acc.", "knn,accuracy", None, True),
    (r"$k$NN F1", "knn,f1", None, True),
    (r"$k$NN G-mean", "knn,gmean", None, True),
    (r"SVM Acc.", "svm,accuracy", None, True),
    (r"SVM F1", "svm,f1", None, True),
    (r"SVM G-mean", "svm,gmean", None, True),
    (r"Runtime (s)", "both,runtime", RED_METHODS, False),
]
METHODS6 = ["Tol-RS", "FR-IC", "Zhou-RS", "FRFS", "COFRS", "Full"]


def cd_value(k: int) -> float:
    q = Q_ALPHA[k]
    return q * math.sqrt(k * (k + 1) / (6 * N_DATASETS))


def nemenyi_cliques(ranks: dict[str, float], cd: float) -> list[list[str]]:
    """Maximal groups of methods whose ranks all lie within CD of each other.

    NOT a union-find/transitive-closure over pairwise-within-CD edges: that
    chains A~B and B~C into one group even when |rank_A - rank_C| > CD, which
    silently draws a group as "not significantly different" when the two ends
    of the chain actually are. A clique bar must have every pairwise gap
    within CD, i.e. max-min over the group < CD, which for values already
    sorted by rank is equivalent to a contiguous run.
    """
    names_sorted = sorted(ranks.keys(), key=lambda m: ranks[m])
    n = len(names_sorted)
    intervals = []
    for i in range(n):
        j = i
        while j + 1 < n and ranks[names_sorted[j + 1]] - ranks[names_sorted[i]] < cd - 1e-9:
            j += 1
        intervals.append((i, j))
    # Keep only maximal intervals (drop any interval fully contained in another).
    maximal = [
        (i, j) for (i, j) in intervals
        if not any(i2 <= i and j <= j2 and (i2, j2) != (i, j) for (i2, j2) in intervals)
    ]
    # De-duplicate while preserving order (two starts can yield the same maximal span).
    seen = set()
    out = []
    for (i, j) in maximal:
        if (i, j) in seen:
            continue
        seen.add((i, j))
        out.append(names_sorted[i:j + 1])
    out.sort(key=lambda g: ranks[g[0]])
    return out


def split_sides(ranks: dict[str, float]) -> tuple[list[str], list[str]]:
    ordered = sorted(ranks.items(), key=lambda x: x[1])
    mid = (ordered[0][1] + ordered[-1][1]) / 2.0
    left, right = [], []
    for name, r in ordered:
        (left if r <= mid else right).append(name)
    if not left:
        left = [ordered[0][0]]
        right = [m for m, _ in ordered[1:]]
    if not right:
        right = [ordered[-1][0]]
        left = [m for m, _ in ordered[:-1]]
    return left, right


def rank_xshift(names: list[str], ranks: dict[str, float], name: str) -> float:
    """Small horizontal offset when two methods share nearly the same rank."""
    same = [n for n in names if abs(ranks[n] - ranks[name]) < 0.02]
    if len(same) <= 1:
        return 0.0
    idx = same.index(name)
    return 0.05 * idx


def emit_panel(panel: dict, ranks_data: dict) -> str:
    k = panel["k"]
    cd = cd_value(k)
    cd_label = f"{cd:.2f}"
    ranks = {m: ranks_data[m] for m in panel["methods"]}
    rmin = 1
    rmax = max(4, math.ceil(max(ranks.values())))
    cliques = nemenyi_cliques(ranks, cd)
    left, right = split_sides(ranks)

    lines = [
        r"\begin{tikzpicture}[x=1cm, y=1cm, every node/.style={inner sep=0pt}]",
        f"  \\cdAxis{{{rmin}}}{{{rmax}}}",
        f"  \\cdCDscale{{{cd_label}}}{{{cd}}}",
        f"  \\cdTitle{{{panel['title']}}}",
    ]
    for i, name in enumerate(left, 1):
        lab = panel["labels"][name]
        xs = rank_xshift(panel["methods"], ranks, name)
        if xs > 0:
            lines.append(
                f"  \\cdRight{{{ranks[name]:.3f}}}{{{lab}}}{{{i}}}{{{xs}}}"
                f"  % {name} (tie, left column)"
            )
        else:
            lines.append(f"  \\cdLeft{{{ranks[name]:.3f}}}{{{lab}}}{{{i}}}")
    for i, name in enumerate(right, 1):
        lab = panel["labels"][name]
        xs = rank_xshift(panel["methods"], ranks, name)
        lines.append(f"  \\cdRight{{{ranks[name]:.3f}}}{{{lab}}}{{{i}}}{{{xs}}}")

    y_levels = [0.20, 0.32, 0.44]
    for ci, group in enumerate(cliques):
        if len(group) < 2:
            continue
        r0 = ranks[group[0]]
        r1 = ranks[group[-1]]
        xs_end = max(rank_xshift(panel["methods"], ranks, m) for m in group)
        y = y_levels[min(ci, len(y_levels) - 1)]
        lines.append(f"  \\cdClique{{{r0:.3f}}}{{{r1:.3f}}}{{{y}}}{{{xs_end}}}")

    lines.append(r"\end{tikzpicture}")
    return "\n".join(lines)


def emit_rank_table(all_ranks: dict) -> str:
    """LaTeX table* of average ranks (separate float, not inside figure*)."""
    lines = [
        r"\begin{table*}[t]",
        r"\begin{threeparttable}",
        r"\centering",
        r"\small",
        r"\caption{Average ranks over 11 datasets (lower is better; Friedman/Nemenyi in Figure~\ref{fig:cd_all}). "
        r"\textbf{Bold}: best per row. Classification ($k=6$ methods): higher metric is better; "
        r"$|R|$ and runtime ($k=5$ reduction methods, Full Set excluded): lower is better.}",
        r"\label{tab:avg_ranks}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccc@{}}",
        r"\toprule",
        r"Metric & Tol-RS & FR-IC\textsuperscript{\dag} & Zhou-RS & FRFS & COFRS & Full \\",
        r"\midrule",
    ]
    for metric_label, key, methods_sub, has_full in TABLE_ROWS:
        data = all_ranks[key]
        methods = METHODS6 if has_full else methods_sub
        vals = {m: data[m] for m in methods}
        best = min(vals.values())
        cells = []
        for m in METHODS6:
            if m not in vals:
                cells.append("---")
            else:
                v = vals[m]
                s = f"{v:.2f}"
                if abs(v - best) < 1e-6:
                    s = r"\textbf{" + s + "}"
                cells.append(s)
        lines.append(metric_label + " & " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular*}",
        r"\begin{tablenotes}[flushleft]",
        r"\footnotesize",
        r"\item[\textsuperscript{a}]Reduct size $|R|$ and runtime rank only the five reduction methods "
        r"(Full Set is the no-reduction control and is excluded). On $|R|$, COFRS attains the best "
        r"(smallest) average rank; the wildcard-tolerance baselines (FR-IC\textsuperscript{\dag}, "
        r"Zhou-RS, FRFS) retain markedly larger reducts (avg.\ 10.2--11.2 attributes).",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table*}",
    ]
    return "\n".join(lines)


def layout_subfigures(subfigs: list[str]) -> str:
    """Arrange subfigures: 7 panels => 3+2+2; 5 => 3+2."""
    n = len(subfigs)
    if n == 8:
        # Two panels per row (48% width each) — readable on single-column figure*
        rows = []
        for i in range(0, 8, 2):
            rows.append("\n\\hfill\n".join(subfigs[i : i + 2]))
        return "\n\\par\\medskip\n".join(rows)
    if n == 7:
        row1 = "\n\\hfill\n".join(subfigs[:3])
        row2 = "\n\\hfill\n".join(subfigs[3:5])
        row3 = "\n\\hfill\n".join(subfigs[5:7])
        return row1 + "\n\\par\\medskip\n" + row2 + "\n\\par\\medskip\n" + row3
    if n == 5:
        row1 = "\n\\hfill\n".join(subfigs[:3])
        row2 = "\n\\hfill\n".join(subfigs[3:5])
        return row1 + "\n\\par\\medskip\n" + row2
    if n >= 4:
        return (
            subfigs[0] + "\n\\hfill\n" + subfigs[1]
            + "\n\\par\\medskip\n"
            + subfigs[2] + "\n\\hfill\n" + subfigs[3]
        )
    return "\n\\hfill\n".join(subfigs)


def subfigure_width(n_panels: int, idx: int) -> float:
    if n_panels == 8:
        return 0.48
    if n_panels == 7:
        return 0.32 if idx < 3 else 0.48
    if n_panels >= 5:
        return 0.32 if idx < 3 else 0.48
    return 0.48


def build_figure_block(all_ranks: dict, include_table: bool = True) -> str:
    subfigs = []
    n_panels = len(PANELS)
    for idx, panel in enumerate(PANELS):
        body = emit_panel(panel, all_ranks[panel["key"]])
        label = panel["key"].replace("both,", "").replace(",", "_")
        cap = panel["title"].replace("$", "").replace(r"\dag", "dag")
        w = subfigure_width(n_panels, idx)
        subfigs.append(
            f"""\\begin{{subfigure}}[t]{{{w:.2f}\\textwidth}}
\\centering
\\resizebox{{\\linewidth}}{{!}}{{% 
{body}%
}}
\\caption{{{cap}}}
\\label{{fig:cd_{label}}}
\\end{{subfigure}}"""
        )

    k6_cd = cd_value(6)
    k5_cd = cd_value(5)
    panel_block = layout_subfigures(subfigs)
    figure_tex = r"""% Auto-generated by generate_cd_diagrams.py (k=6 methods) — do not edit by hand
\newcommand{\CDunit}{1.12}
\newcommand{\CDlabelL}{-2.55}

\newcommand{\cdCDscale}[2]{%
  \pgfmathsetmacro{\cdlen}{#2*\CDunit}%
  \draw[gray!70, line width=0.9pt, <->]
    (0,0.95) -- (\cdlen,0.95)
    node[midway, above=2pt, font=\footnotesize] {CD$=#1$};
}

\newcommand{\cdAxis}[2]{%
  \pgfmathsetmacro{\xmin}{(#1-1)*\CDunit}%
  \pgfmathsetmacro{\xmax}{(#2-1)*\CDunit}%
  \pgfmathsetmacro{\CDaxisEnd}{\xmax}%
  \pgfmathsetmacro{\CDaxisMid}{0.5*(\xmin+\xmax)}%
  \draw[thick] (\xmin,0) -- (\xmax,0);
  \foreach \r in {1,2,3,4,5,6} {%
    \pgfmathtruncatemacro{\ri}{\r}%
    \ifnum\ri<#1\relax\else
      \ifnum\ri>#2\relax\else
        \pgfmathsetmacro{\x}{(\r-1)*\CDunit}%
        \draw (\x,0.07) -- (\x,-0.07);
        \node[above=3pt, font=\footnotesize] at (\x,0) {\r};
      \fi
    \fi
  }%
}

\newcommand{\cdLeft}[3]{%
  \pgfmathsetmacro{\xr}{(#1-1)*\CDunit}%
  \pgfmathsetmacro{\y}{-0.40*#3}%
  \draw (\xr,0) -- (\xr,\y) -- (\CDlabelL,\y);
  \node[anchor=east, font=\normalsize] at (\CDlabelL,\y) {#2};
}

\newcommand{\cdRight}[4]{%
  \pgfmathsetmacro{\xr}{(#1-1)*\CDunit + #4}%
  \pgfmathsetmacro{\y}{-0.40*#3}%
  \pgfmathsetmacro{\xR}{\CDaxisEnd+2.05}%
  \draw (\xr,0) -- (\xr,\y) -- (\xR,\y);
  \node[anchor=west, font=\normalsize] at (\xR,\y) {#2};
}

\newcommand{\cdClique}[4]{%
  \pgfmathsetmacro{\xa}{(#1-1)*\CDunit}%
  \pgfmathsetmacro{\xb}{(#2-1)*\CDunit + #4}%
  \draw[line width=2.2pt] (\xa,#3) -- (\xb,#3);
}

\newcommand{\cdTitle}[1]{%
  \node[font=\normalsize\bfseries] at (\CDaxisMid,1.35) {#1};
}

\begin{figure*}[!t]
\centering
""" + panel_block + r"""
\caption{Critical Difference (CD) diagrams (Dem\v{s}ar~\cite{Demsar2006}) for every metric in Table~\ref{tab:avg_ranks}.
$N=11$ benchmarks, $\alpha=0.05$; \textbf{lower rank is better}.
Thick bars connect methods whose average ranks differ by less than the critical difference (Nemenyi):
classification compares $k=6$ methods (Tol-RS, FR-IC\textsuperscript{\dag}, Zhou-RS, FRFS, COFRS, Full), CD$\approx""" + f"{k6_cd:.2f}" + r"""$;
$|R|$ and runtime compare $k=5$ reduction methods (Full Set excluded), CD$\approx""" + f"{k5_cd:.2f}" + r"""$.
On $|R|$, COFRS and Tol-RS form one clique, separated from the larger-reduct FR-IC\textsuperscript{\dag}/Zhou-RS/FRFS group.
For every classification metric a single bar spans all six methods, indicating no significant separation (consistent with the non-significant Friedman tests).}
\label{fig:cd_all}
\end{figure*}
"""
    if not include_table:
        return figure_tex
    return figure_tex + "\n" + emit_rank_table(all_ranks)


def main() -> None:
    with open(result_file("rank_results.json")) as f:
        all_ranks = json.load(f)

    figure_block = build_figure_block(all_ranks, include_table=False)
    rank_table = emit_rank_table(all_ranks)
    full = figure_block + "\n\n" + rank_table

    out_path = OUTPUT / "fig_cd_diagrams.tex"
    out_path.write_text(full, encoding="utf-8")
    print(f"Wrote {out_path}")
    print("Copy the CD block into the manuscript if regenerating the manuscript.")


if __name__ == "__main__":
    main()
