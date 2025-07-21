import aloe
from aloe.model_validation import check_device

engine = aloe.aloe(input_file="test.csv", use_gpu=True)
engine.add_step(aloe.StereoIsoConfig())  # Generate stereoisomers
engine.add_step(aloe.ConformerConfig())  # Ember conformers
engine.add_step(aloe.OptConfig())  # Optimize conformers
engine.add_step(aloe.RankConfig(k=3))  # Rank optimized conformers, pick the best 3
engine.add_step(aloe.ThermoConfig())  # Thermochemistry calculations via ASE
output_file = engine.run()  # Asynchronous execution

device = check_device(use_gpu=True, gpu_idx=0)
print(f"[DEBUG] Running optimization on device: {device}")
print(output_file)
