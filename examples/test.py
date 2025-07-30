import aloe

if __name__ == "__main__":
    engine = aloe.aloe(input_file="ids.csv", use_gpu=True, gpu_idx=0)
    engine.add_step(aloe.StereoIsoConfig())  # Generate stereoisomers
    engine.add_step(aloe.ConformerConfig())  # Ember conformers
    engine.add_step(aloe.OptConfig())  # Optimize conformers
    engine.add_step(aloe.RankConfig(k=3, n_workers=5))  # Rank optimized conformers, pick the best 3
    engine.add_step(aloe.ThermoConfig())  # Thermochemistry calculations via ASE
    output_file = engine.run()  # Asynchronous execution
    print(f"Output file: {output_file}")

