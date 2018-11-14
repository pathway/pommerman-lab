"""The baseline Pommerman environment.

This evironment acts as game manager for Pommerman. Further environments,
such as in v1.py, will inherit from this.
"""
import json

import numpy as np
import time
from gym import spaces
from gym.utils import seeding
import gym

from .. import characters
from .. import constants
from .. import forward_model
from .. import graphics
from .. import utility

from .. import pomsettings
import random
import os


class Pomme(gym.Env):
    '''The base pommerman env.'''
    metadata = {
        'render.modes': ['human', 'rgb_array', 'rgb_pixel'],
    }

    _num_bonus_powerups = 0
    _num_bonus_bombs = 0
    _num_bomb_drops = 0

    def __init__(self,
                 render_fps=None,
                 game_type=None,
                 board_size=None,
                 agent_view_size=None,
                 num_rigid=None,
                 num_wood=None,
                 num_items=None,
                 max_steps=1000,
                 is_partially_observable=False,
                 env=None,
                 **kwargs):
        self._render_fps = render_fps
        self._intended_actions = []
        self._agents = None
        self._game_type = game_type
        self._board_size = board_size
        self._agent_view_size = agent_view_size
        self._num_rigid = num_rigid
        self._num_wood = num_wood
        self._num_items = num_items
        self._max_steps = max_steps
        self._viewer = None
        self._is_partially_observable = is_partially_observable
        self._env = env

        self.training_agent = None
        self.model = forward_model.ForwardModel()

        self.immortatron_folder = 'deaths-8-kick/'
        self.immortatron_mode = None #'R' # W:write,R:Read,None:none
        self.immortatron_init_death_prob = 1.0


        # This can be changed through set_render_mode
        # or from the cli tool using '--render_mode=MODE_TYPE'
        self._mode = 'human'

        # Observation and Action Spaces. These are both geared towards a single
        # agent even though the environment expects actions and returns
        # observations for all four agents. We do this so that it's clear what
        # the actions and obs are for a single agent. Wrt the observations,
        # they are actually returned as a dict for easier understanding.
        self._set_action_space()
        self._set_observation_space()

    def _set_action_space(self):
        self.action_space = spaces.Discrete(6)

    def set_render_mode(self, mode):
        self._mode = mode

    def _set_observation_space(self):
        """The Observation Space for each agent.

        There are a total of 3*board_size^2+12 observations:
        - all of the board (board_size^2)
        - bomb blast strength (board_size^2).
        - bomb life (board_size^2)
        - agent's position (2)
        - player ammo counts (1)
        - blast strength (1)
        - can_kick (1)
        - teammate (one of {AgentDummy.value, Agent3.value}).
        - enemies (three of {AgentDummy.value, Agent3.value}).
        """
        bss = self._board_size**2
        min_obs = [0] * 3 * bss + [0] * 5 + [constants.Item.AgentDummy.value
                                            ] * 4
        max_obs = [len(constants.Item)] * bss + [self._board_size
                                                ] * bss + [25] * bss
        max_obs += [self._board_size] * 2 + [self._num_items] * 2 + [1]
        max_obs += [constants.Item.Agent3.value] * 4
        self.observation_space = spaces.Box(
            np.array(min_obs), np.array(max_obs))

    def set_agents(self, agents):
        self._agents = agents

    def set_training_agent(self, agent_id):
        self.training_agent = agent_id

    def set_init_game_state(self, game_state_file):
        """Set the initial game state.

        The expected game_state_file JSON format is:
          - agents: list of agents serialized (agent_id, is_alive, position,
            ammo, blast_strength, can_kick)
          - board: board matrix topology (board_size^2)
          - board_size: board size
          - bombs: list of bombs serialized (position, bomber_id, life,
            blast_strength, moving_direction)
          - flames: list of flames serialized (position, life)
          - items: list of item by position
          - step_count: step count

        Args:
          game_state_file: JSON File input.
        """
        self._init_game_state = None
        if game_state_file:
            with open(game_state_file, 'r') as f:
                self._init_game_state = json.loads(f.read())

    def make_board(self):
        self._board = utility.make_board(self._board_size, self._num_rigid,
                                         self._num_wood)

    def add_random_bomb(self):

        miss = 0

        row = random.randint(0, len(self._board) - 1)
        col = random.randint(0, len(self._board[0]) - 1)
        if self._board[row, col] != constants.Item.Passage.value:
            miss += 1
            if miss > 100:
                return # protect against infinite loop if too many bombs to fit

        self._board[row, col] = constants.Item.Bomb.value

        agent = self._agents[random.randint(0, len(self._agents) - 1)]

        #MAX_BLAST=10
        #MAX_TICKS = 10
        MIN_BLAST=2
        MAX_BLAST=4
        MIN_TICKS = 6
        MAX_TICKS = 10
        bs = random.randint(MIN_BLAST, MAX_BLAST)  # agent._blast_strength
        bomb = characters.Bomb(agent, (row, col), random.randint(MIN_TICKS, MAX_TICKS), bs)

        import stats_help
        a = [constants.Action.Right,
             constants.Action.Left,
             constants.Action.Down,
             constants.Action.Up,
             constants.Action.Stop]
        weights=[1,1,1,1,1]
        mov_choice=stats_help.weighted_choice(a,weights)
        if mov_choice!=constants.Action.Stop:
            bomb.moving_direction=mov_choice
        self._bombs.append(bomb)


    def make_items(self):
        self._items = utility.make_items(self._board, self._num_items, self._num_bonus_powerups)

        # now place bonus bombs
        nbb= self._num_bonus_bombs
        while nbb > 0:
            self.add_random_bomb()
            nbb -= 1


    def act(self, obs):
        agents = [agent for agent in self._agents \
                  if agent.agent_id != self.training_agent]
        return self.model.act(agents, obs, self.action_space)

    def get_observations(self):
        self.observations = self.model.get_observations(
            self._board, self._agents, self._bombs,
            self._is_partially_observable, self._agent_view_size,
            self._game_type, self._env)

        import stats_help

        training_agent_index = pomsettings.pomset.training_agent_index
        #print('Read: Training agent is: ', pomsettings.pomset.training_agent_index)
        #stats_help._print_object_info('obs',self.observations)
        pomsettings.dirty_stash['agent_obs_raw'] = self.observations[training_agent_index]

        for obs in self.observations:
            obs['step_count'] = self._step_count

        self.observations_complete = self.model.get_observations_complete(
            self._board, self._agents, self._bombs,
            10, True,
            self._game_type, self._env)

        pomsettings.dirty_stash['global_obs_raw'] = self.observations_complete

        return self.observations

    def _get_rewards_standard(self):
        return self.model.get_rewards_standard(self._agents, self._game_type,
                                      self._step_count, self._max_steps)

    def _get_rewards_shaped(self):
        return self.model.get_rewards_shaped(self._agents, self._game_type,
                                      self._step_count, self._max_steps)

    def _get_done(self):
        return self.model.get_done(self._agents, self._step_count,
                                   self._max_steps, self._game_type,
                                   self.training_agent)

    def _get_info(self, done, rewards):
        return self.model.get_info(done, rewards, self._game_type, self._agents)



    def pop_game_stack(self, index=0):
        if len(self.game_stack) >= index:
            return self.game_stack.pop(index)

    def push_game_stack(self):
        info = self.get_json_info()
        self.game_stack.append(info)
        MAX_GAMESTACK=20
        if len(self.game_stack) > MAX_GAMESTACK:
            self.pop_game_stack()

    def reset_game_stack(self):
        self.game_stack = []


    def reset(self):
        assert (self._agents is not None)
        self.started_from_death = True # always start with default

        if self.immortatron_mode=='R':
            rnd = random.uniform(0.0,1.0)
            if rnd <=self.immortatron_init_death_prob:
                print('Deathtron roll HIT')
                try:
                    # pick a random file from death folder
                    # game_state_file = ...
                    randfile = random.choice(os.listdir(self.immortatron_folder))  # change dir name to whatever
                    print('Loading:',randfile)
                    # load
                    self.set_init_game_state(self.immortatron_folder+randfile)
                    self.started_from_death=True
                    print('Loaded:', randfile)
                except Exception as e:
                    print('Failed', e, str(e))
                    pass
            else: print('Deathtron roll missed')

        if self._init_game_state is not None:
            self.set_json_info()
        else:
            self._step_count = 0
            self._bombs = []
            self.make_board()
            self.make_items()
            self._flames = []
            self._powerups = []

            debug_agent_finder=False
            if debug_agent_finder:
                print(self._board)
            for agent_id, agent in enumerate(self._agents):
                if debug_agent_finder:
                    print( utility.agent_value(agent_id) )
                pos = np.where(self._board == utility.agent_value(agent_id))
                try:
                    row = pos[0][0]
                    col = pos[1][0]
                    agent.set_start_position((row, col))
                except:
                    print('agent lookup failed')
                    print(agent_id,agent)
                    print(self._board)
                    print('---')
                    pass

                agent.reset()

        self.reset_game_stack()
        self.push_game_stack()

        return self.get_observations()

    def seed(self, seed=None):
        gym.spaces.prng.seed(seed)
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def step(self, actions):
        self._intended_actions = actions

        max_blast_strength = self._agent_view_size or 10
        result = self.model.step(
            actions,
            self._board,
            self._agents,
            self._bombs,
            self._items,
            self._flames,
            max_blast_strength=max_blast_strength)
        self._board, self._agents, self._bombs, self._items, self._flames = \
                                                                    result[:5]
        done = self._get_done()

        if self._num_bomb_drops:
            bd = self._num_bomb_drops
            while bd > 1.0:
                for i in range(0,int(self._num_bomb_drops)):
                    bd -= 1.0
                    self.add_random_bomb()

            if bd > 0.0:
                if random.random() <= bd:
                    self.add_random_bomb()
                bd=0.0

        obs = self.get_observations()

        self.push_game_stack()


        standard_reward = self._get_rewards_standard()

        # strangely, get_info depends on exact reward values.
        # so we need to submit standard_reward here
        info = self._get_info(done, standard_reward)
        if done:
            #print("REWARD:",reward,self._step_count)
            pass

        shaped_reward = self._get_rewards_shaped()

        if self.immortatron_mode=='W' and done and not self.started_from_death:
            azr=standard_reward[0]
            print('Agent 0 standard reward:',azr )

            # if its a death, save this
            if azr==-1:

                def save_death(index=0):
                    print('Xxxxxxxxxxxx DEATH: saving....   xxxxxxxxxxxxxxX')
                    state = self.pop_game_stack(index)

                    import random, string
                    randhash = ''.join(random.choices(string.ascii_letters + string.digits, k=16))

                    self.save_json(self.immortatron_folder,prefix=randhash,info=state)
                save_death(0)
                save_death(5)
                save_death(10)
                save_death(15)

        if done:
            # Callback to let the agents know that the game has ended.
            for agent in self._agents:
                agent.episode_end(shaped_reward[agent.agent_id])

        self._step_count += 1
        return obs, shaped_reward, done, info

    def render(self,
               mode=None,
               close=False,
               record_pngs_dir=None,
               record_json_dir=None,
               do_sleep=True):
        if close:
            self.close()
            return

        mode = mode or self._mode or 'human'

        if mode == 'rgb_array':
            rgb_array = graphics.PixelViewer.rgb_array(
                self._board, self._board_size, self._agents,
                self._is_partially_observable, self._agent_view_size)
            return rgb_array[0]

        if self._viewer is None:
            if mode == 'rgb_pixel':
                self._viewer = graphics.PixelViewer(
                    board_size=self._board_size,
                    agents=self._agents,
                    agent_view_size=self._agent_view_size,
                    partially_observable=self._is_partially_observable)
            else:
                self._viewer = graphics.PommeViewer(
                    board_size=self._board_size,
                    agents=self._agents,
                    partially_observable=self._is_partially_observable,
                    agent_view_size=self._agent_view_size,
                    game_type=self._game_type)

            if getattr(self,'_q_values_cache',None):
                info_dict = { '_q_values_cache': self._q_values_cache}
            else:
                info_dict = {}
            self._viewer.set_info_dict(info_dict)

            self._viewer.set_board(self._board)
            self._viewer.set_agents(self._agents)
            self._viewer.set_step(self._step_count)
            self._viewer.set_bombs(self._bombs)
            self._viewer.render()

            # Register all agents which need human input with Pyglet.
            # This needs to be done here as the first `imshow` creates the
            # window. Using `push_handlers` allows for easily creating agents
            # that use other Pyglet inputs such as joystick, for example.
            for agent in self._agents:
                if agent.has_user_input():
                    self._viewer.window.push_handlers(agent)
        else:
            if getattr(self,'_q_values_cache',None):
                info_dict = { '_q_values_cache': self._q_values_cache}
            else:
                info_dict = {}
            self._viewer.set_info_dict(info_dict)

            self._viewer.set_board(self._board)
            self._viewer.set_agents(self._agents)
            self._viewer.set_step(self._step_count)
            self._viewer.set_bombs(self._bombs)
            self._viewer.render()

        if record_pngs_dir:
            self._viewer.save(record_pngs_dir)
        if record_json_dir:
            self.save_json(record_json_dir)

        if do_sleep:
            time.sleep(1.0 / self._render_fps)

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

        for agent in self._agents:
            agent.shutdown()

    @staticmethod
    def featurize(obs):
        board = obs["board"].reshape(-1).astype(np.float32)
        bomb_blast_strength = obs["bomb_blast_strength"].reshape(-1) \
                                                        .astype(np.float32)
        bomb_life = obs["bomb_life"].reshape(-1).astype(np.float32)
        position = utility.make_np_float(obs["position"])
        ammo = utility.make_np_float([obs["ammo"]])
        blast_strength = utility.make_np_float([obs["blast_strength"]])
        can_kick = utility.make_np_float([obs["can_kick"]])

        teammate = utility.make_np_float([obs["teammate"].value])
        enemies = utility.make_np_float([e.value for e in obs["enemies"]])
        return np.concatenate(
            (board, bomb_blast_strength, bomb_life, position, ammo,
             blast_strength, can_kick, teammate, enemies))

    def save_json(self, record_json_dir,prefix='',info=None,):
        if info is None:
            info = self.get_json_info()
        count = "{0:0=3d}".format(int(info['step_count']))
        suffix = str(prefix) + str(count) + '.json'
        path = os.path.join(record_json_dir, suffix)
        with open(path, 'w') as f:
            f.write(json.dumps(info, sort_keys=True, indent=4))

    def get_json_info(self):
        """Returns a json snapshot of the current game state."""
        ret = {
            'board_size': self._board_size,
            'step_count': self._step_count,
            'board': self._board,
            'agents': self._agents,
            'bombs': self._bombs,
            'flames': self._flames,
            'items': [[k, i] for k, i in self._items.items()],
            'intended_actions': self._intended_actions
        }
        for key, value in ret.items():
            ret[key] = json.dumps(value, cls=utility.PommermanJSONEncoder)
        return ret

    def set_json_info(self):
        """Sets the game state as the init_game_state."""
        board_size = int(self._init_game_state['board_size'])
        self._board_size = board_size
        self._step_count = int(self._init_game_state['step_count'])

        board_array = json.loads(self._init_game_state['board'])
        self._board = np.ones((board_size, board_size)).astype(np.uint8)
        self._board *= constants.Item.Passage.value
        for x in range(self._board_size):
            for y in range(self._board_size):
                self._board[x, y] = board_array[x][y]

        self._items = {}
        item_array = json.loads(self._init_game_state['items'])
        for i in item_array:
            self._items[tuple(i[0])] = i[1]

        agent_array = json.loads(self._init_game_state['agents'])
        for a in agent_array:
            agent = next(x for x in self._agents \
                         if x.agent_id == a['agent_id'])
            agent.set_start_position((a['position'][0], a['position'][1]))
            agent.reset(
                int(a['ammo']), bool(a['is_alive']), int(a['blast_strength']),
                bool(a['can_kick']))

        self._bombs = []
        bomb_array = json.loads(self._init_game_state['bombs'])
        for b in bomb_array:
            bomber = next(x for x in self._agents \
                          if x.agent_id == b['bomber_id'])
            moving_direction = b['moving_direction']
            if moving_direction is not None:
                moving_direction = constants.Action(moving_direction)
            self._bombs.append(
                characters.Bomb(bomber, tuple(b['position']), int(b['life']),
                                int(b['blast_strength']), moving_direction))

        self._flames = []
        flame_array = json.loads(self._init_game_state['flames'])
        for f in flame_array:
            self._flames.append(
                characters.Flame(tuple(f['position']), f['life']))
