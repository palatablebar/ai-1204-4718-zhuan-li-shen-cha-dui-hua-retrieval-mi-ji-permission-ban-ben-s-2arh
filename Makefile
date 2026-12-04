.PHONY: test demo degraded serve clean

PYTHONPATH := src

test:
	PYTHONPATH=$(PYTHONPATH) python3 -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=$(PYTHONPATH) python3 -m patent_rag_vault.cli demo

degraded:
	PYTHONPATH=$(PYTHONPATH) python3 -m patent_rag_vault.cli degraded

serve:
	PYTHONPATH=$(PYTHONPATH) python3 -m patent_rag_vault.server --host 127.0.0.1 --port 8000

clean:
	find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
	rm -rf data/*.sqlite3*
