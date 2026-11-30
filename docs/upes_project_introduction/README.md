# UPES Academic Project Introduction — ClaimPreserve

**University:** University of Petroleum and Energy Studies (UPES), Dehradun  
**School:** School of Computer Science  
**Project Title:** Explainable Radiology Report Simplification Using Atomic Clinical Claim Extraction and Natural Language Inference Verification  
**Subtitle:** ClaimPreserve: A Local, Privacy-Preserving Clinical Natural Language Processing Pipeline  
**Semester:** Semester VII  
**Academic Session:** 2025–2026  

## Authors & Faculty Mentor

### Submitted by
1. **Saransh Sinha** — University Registration No.: `500126090` | Batch: `13`
2. **Ashmit Dodwal** — University Registration No.: `500126262` | Batch: `14`
3. **Charanjeet Singh** — University Registration No.: `500125049` | Batch: `14`

### Submitted under the guidance of
- **Dr. Toseef Iqbal**

---

## Package Contents

| File | Description |
| :--- | :--- |
| `main.tex` | Primary Overleaf-ready LaTeX source (`XeLaTeX` / `LuaLaTeX`, A4, 1-inch margins, 12 pt Times New Roman / TeX Gyre Termes, 1.5 spacing, TikZ Figure 1, booktabs Table 1, APA 7th references). |
| `upes_logo.png` | Official UPES logo PNG (`1566 x 609`, sourced directly from `myupes-beta.upes.ac.in`), placed in the project root and rendered on Page 1 with original proportions. |
| `project_introduction.md` | Complete synchronized Markdown edition of the Project Introduction prose and APA 7th references. |
| `main.pdf` | Locally compiled reference PDF generated with `xelatex` from `main.tex`. |
| `README.md` | Compilation guide, Overleaf settings, and institutional metadata checklist. |

---

## How to Compile on Overleaf

1. Create a new blank project in **Overleaf** (or upload `main.tex` and `upes_logo.png` directly into the root folder of your Overleaf project).
2. Open the **Menu** (top-left button in Overleaf) and set **Compiler** to **`XeLaTeX`** (or **`LuaLaTeX`**).  
   > Do not use `pdfLaTeX`, because `main.tex` uses the `fontspec` package to load Times New Roman / TeX Gyre Termes cleanly.
3. Click **Recompile**. Overleaf automatically runs the necessary passes so `\ref{fig:architecture}` and `\ref{tab:stages}` resolve cleanly.

### Font Handling on Overleaf
`main.tex` checks for installed system fonts using `\IfFontExistsTF`:
- Uses **Times New Roman** where available (standard on Windows workstations),
- Falls back cleanly to **Liberation Serif** or **TeX Gyre Termes** (pre-installed in Overleaf's TeX Live environment) with identical Times metric proportions.

### Logo Placement Note
`upes_logo.png` must remain in the same root directory as `main.tex`. If `upes_logo.png` is temporarily removed, `main.tex` automatically displays a labelled institutional logo placeholder box rather than raising a missing-file compilation error.

---

## Local Command-Line Compilation

From inside `docs/upes_project_introduction/`, run `xelatex` twice so cross-references settle:

```bash
xelatex -interaction=nonstopmode main.tex
xelatex -interaction=nonstopmode main.tex
```

### Standard LaTeX Packages Required
`geometry`, `fontspec`, `setspace`, `graphicx`, `xcolor`, `titlesec`, `fancyhdr`, `booktabs`, `tabularx`, `array`, `caption`, `enumitem`, `indentfirst`, `tikz` (`arrows.meta`, `positioning`, `shapes.geometric`), `hyperref`. All packages are included in Overleaf's default TeX Live distribution and standard MiKTeX/TeX Live installations.
