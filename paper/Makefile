# Two builds from one source:
#   make anon      -> paper_anon.pdf      (anonymous submission: no names, repository link withheld)
#   make preprint  -> paper_preprint.pdf  (named technical report for arXiv)
LATEX = pdflatex -interaction=nonstopmode -halt-on-error
all: anon preprint
anon:
	$(LATEX) -jobname=paper_anon main.tex >/dev/null; bibtex paper_anon >/dev/null
	$(LATEX) -jobname=paper_anon main.tex >/dev/null; $(LATEX) -jobname=paper_anon main.tex | grep -E "Output written|Warning: (Citation|Reference)" || true
preprint:
	$(LATEX) -jobname=paper_preprint "\def\PREPRINT{}\input{main.tex}" >/dev/null; bibtex paper_preprint >/dev/null
	$(LATEX) -jobname=paper_preprint "\def\PREPRINT{}\input{main.tex}" >/dev/null; $(LATEX) -jobname=paper_preprint "\def\PREPRINT{}\input{main.tex}" | grep -E "Output written|Warning: (Citation|Reference)" || true
clean:
	rm -f *.aux *.bbl *.blg *.log *.out
.PHONY: all anon preprint clean
