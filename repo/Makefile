# Сборка курсовой работы: пакет feq + LaTeX-отчёт.
# Требуется: python3, numpy, scipy, matplotlib, pytest, xelatex.

PYTHON  ?= python3
REPORT  ?= ../report
RESULTS ?= results
FIGURES ?= figures

.PHONY: all test exp tables listings figures report clean dist help

help:
	@echo "make test      - прогнать 114 тестов pytest"
	@echo "make exp       - 8 экспериментов -> $(RESULTS)/, $(FIGURES)/"
	@echo "make tables    - LaTeX-таблицы -> $(REPORT)/tables/"
	@echo "make listings  - листинги -> $(REPORT)/listings/"
	@echo "make figures   - скопировать графики в $(REPORT)/figures/"
	@echo "make report    - собрать $(REPORT)/report.pdf (XeLaTeX)"
	@echo "make all       - exp + tables + listings + report"
	@echo "make clean     - удалить временные файлы LaTeX и кеш Python"
	@echo "make dist      - собрать архив с исходниками и PDF"

# Порядок важен: таблицы и листинги нужны до сборки PDF,
# графики — тоже. Поэтому report зависит от них, а не наоборот.
test:
	$(PYTHON) -m pytest -q

exp:
	$(PYTHON) scripts/run_experiments.py --out $(RESULTS) --figures $(FIGURES)

tables:
	$(PYTHON) scripts/make_tables.py --results $(RESULTS) --out $(REPORT)/tables

listings:
	$(PYTHON) scripts/extract_listings.py --out $(REPORT)/listings

figures:
	mkdir -p $(REPORT)/figures && cp $(FIGURES)/*.pdf $(REPORT)/figures/

report: figures tables listings
	cd $(REPORT) && latexmk -xelatex -interaction=nonstopmode report.tex

all: exp tables listings report
	@echo "готово: $(REPORT)/report.pdf"

clean:
	cd $(REPORT) && latexmk -C report.tex >/dev/null 2>&1 || true
	rm -rf .pytest_cache __pycache__ feq/__pycache__ tests/__pycache__ scripts/__pycache__

dist:
	mkdir -p ../dist
	cd .. && zip -qr dist/coursework_integral_equations.zip repo report \
	  -x '*pytest_cache*' -x '*__pycache__*' \
	  -x 'report/*.aux' -x 'report/*.log' -x 'report/*.out' -x 'report/*.toc' \
	  -x 'report/*.fls' -x 'report/*.fdb_latexmk' -x 'report/*.xdv' \
	  -x 'report/*.synctex.gz'
	@ls -lh ../dist/coursework_integral_equations.zip
