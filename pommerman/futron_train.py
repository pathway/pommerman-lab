from pommerman import obs_transformer
from pommerman import memtron


print("Futron trainer")
example_obs = obs_transformer.ObsTransformer.load_obs()
example_obs = obs_transformer.ObsTransformer.obs_preproc_strategy(example_obs, strat='board_3d')
obs_shape = example_obs.shape
print(obs_shape)
model_path='futron_model_10_2p4f.keras'
futron = memtron.Futron(obs_shape,model_path=model_path)
futron.train_step()
