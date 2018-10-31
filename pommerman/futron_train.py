from pommerman import obs_transformer
from pommerman import memtron


print("Futron trainer")
example_obs = obs_transformer.ObsTransformer.load_obs()
example_obs = obs_transformer.ObsTransformer.obs_preproc_strategy(example_obs, strat='board_3d')
obs_shape = example_obs.shape
print(obs_shape)
futron = memtron.Futron(obs_shape)
futron.train_step()
