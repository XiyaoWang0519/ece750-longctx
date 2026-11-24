# Package the committed simulator and the data needed to run its examples.
SIMULATOR_FILES := analysis/kimi_workload_simulator.py \
	analysis/kimi_concurrent_simulator.py analysis/kimi_sim_predict.py \
	analysis/kimi_expanded_simulator.py analysis/kimi_expanded_prefill_simulator.py \
	scripts/compare_kimi_workload_training.py docs/3-out-of-scope/simulator/kimi-workload-simulator.md \
	examples/kimi-workload/three-requests.json examples/kimi-workload/models-v1.json \
	results/kimi-position-correction-v1/scenario.json results/kimi-step-repair-v2/result \
	results/kimi-expanded-20261104/training-refined-v5.json \
	results/kimi-expanded-20261104/prefill-training-refined-v5.json \
	results/kimi-expanded-20261104/calibration-short-t4-r2/measure.jsonl \
	results/kimi-expanded-20261104/prefill-short-r2/prefill.jsonl

.PHONY: simulator
simulator:
	mkdir -p dist
	git archive --format=tar.gz --prefix=kimi-simulator/ -o dist/kimi-simulator.tar.gz.tmp HEAD -- $(SIMULATOR_FILES)
	mv dist/kimi-simulator.tar.gz.tmp dist/kimi-simulator.tar.gz
