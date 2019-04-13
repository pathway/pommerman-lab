'''Module to manage and advanced game state'''
from collections import defaultdict

import numpy as np

from . import constants
from . import characters
from . import utility
import copy

from .agents.agentlibs import *

from pprint import pprint as pp


DEBUG_INVALID=False

def parse_reward_string(str):
    # str="0.25*survival-time+0.5*valid_anxious+0.05*std"
    # return like [ ('survival-time', 0.25), ('valid_anxious', 0.5), ('std', 0.05), ]

    parts = str.split("+")
    #print(parts)

    facts=[]

    for part in parts:
        pair = part.split("*")
        #print(pair)
        factor = float(pair[0])
        label = pair[1]

        facts.append( (label,factor))

    #print(facts)
    return facts


class ForwardModel(object):
    """Class for helping with the [forward] modeling of the game state."""

    _tracker = True
    _track_agent_actions_attempted=None     # actions tried to do
    _track_agent_actions_exec=None          # actions actually executed
    _track_agent_actions_invalid=None       # actions that could not be exec'd because they were invalid
    _track_agent_actions_invalid_move=None       # actions that could not be exec'd because they were invalid
    _track_agent_actions_invalid_bomb=None       # actions that could not be exec'd because they were invalid
    _track_agent_actions_extra=None         # kicks, dies, kills, etc
    _end_if_training_agent_dies = False      # TODO: better in train mode
    r_cum={}

    def __init__(self):
        self._reset_tracking()

    def _reset_tracking(self):
        NUM_AGENTS = 4
        NUM_ACTIONS = 6
        self._track_agent_actions_attempted = np.zeros([NUM_AGENTS, NUM_ACTIONS])
        self._track_agent_actions_exec = np.zeros([NUM_AGENTS, NUM_ACTIONS])
        self._track_agent_actions_invalid = np.zeros([NUM_AGENTS, NUM_ACTIONS])
        self._track_agent_actions_invalid_move = np.zeros([NUM_AGENTS])
        self._track_agent_actions_invalid_bomb = np.zeros([NUM_AGENTS])

        self._track_agent_actions_extra= []

        dic = {}
        extra_dic={'kick':0,'kill':0,'kill_ally':0,'kill_enemy':0,'kill_self':0,'die':0,'deaths_enemy':0,'deaths_ally':0,'jostle':0,'pu_all':0,'pu_kick':0,'pu_am':0,'pu_rng':0,'wood_burn':0, 'get_kick':0,}
        for a in range(0, NUM_AGENTS):
            self._track_agent_actions_extra.append(extra_dic.copy())

    def _print_tracking(self):
        return
        print('attempt',self._track_agent_actions_attempted)
        print('exec',self._track_agent_actions_exec)
        print('inv',self._track_agent_actions_invalid)
        print('extra',self._track_agent_actions_extra)

    def run(self,
            num_times,
            board,
            agents,
            bombs,
            items,
            flames,
            is_partially_observable,
            agent_view_size,
            action_space,
            training_agent=None,
            is_communicative=False):
        """Run the forward model.

        Args:
          num_times: The number of times to run it for. This is a maximum and
            it will stop early if we reach a done.
          board: The board state to run it from.
          agents: The agents to use to run it.
          bombs: The starting bombs.
          items: The starting items.
          flames: The starting flames.
          is_partially_observable: Whether the board is partially observable or
            not. Only applies to TeamRadio.
          agent_view_size: If it's partially observable, then the size of the
            square that the agent can view.
          action_space: The actions that each agent can take.
          training_agent: The training agent to pass to done.
          is_communicative: Whether the action depends on communication
            observations as well.

        Returns:
          steps: The list of step results, which are each a dict of "obs",
            "next_obs", "reward", "action".
          board: Updated board.
          agents: Updated agents, same models though.
          bombs: Updated bombs.
          items: Updated items.
          flames: Updated flames.
          done: Whether we completed the game in these steps.
          info: The result of the game if it's completed.
        """
        steps = []
        for _ in num_times:
            obs = self.get_observations(
                board, agents, bombs, is_partially_observable, agent_view_size)
            actions = self.act(
                agents, obs, action_space, is_communicative=is_communicative)

            # RC: track actions
            if self._tracker or True:
                for ag_idx in range(0,len(actions)):
                    self._track_agent_actions_attempted[ag_idx][ actions[ag_idx] ]+=1

            #print(self._track_agent_actions_attempted)

            board, agents, bombs, items, flames = self.step(
                actions, board, agents, bombs, items, flames)
            next_obs = self.get_observations(
                board, agents, bombs, is_partially_observable, agent_view_size)

            global_obs = self.get_observations_complete(
                board, agents, bombs, is_partially_observable=False, agent_view_size=10)

            # memtron.memerate

            reward = self.get_rewards(agents, game_type, step_count, max_steps)
            done = self.get_done(agents, game_type, step_count, max_steps,
                                 training_agent)
            info = self.get_info(done, rewards, game_type, agents)

            steps.append({
                "obs": obs,
                "next_obs": next_obs,
                "reward": reward,
                "actions": actions,
            })
            if done:
                # Callback to let the agents know that the game has ended.
                for agent in agents:
                    agent.episode_end(reward[agent.agent_id])
                break
        return steps, board, agents, bombs, items, flames, done, info

    @staticmethod
    def act(agents, obs, action_space, is_communicative=False):
        """Returns actions for each agent in this list.

        Args:
          agents: A list of agent objects.
          obs: A list of matching observations per agent.
          action_space: The action space for the environment using this model.
          is_communicative: Whether the action depends on communication
            observations as well.

        Returns a list of actions.
        """

        def act_ex_communication(agent):
            '''Handles agent's move without communication'''
            if agent.is_alive:
                return agent.act(obs[agent.agent_id], action_space=action_space)
            else:
                return constants.Action.Stop.value

        def act_with_communication(agent):
            '''Handles agent's move with communication'''
            if agent.is_alive:
                action = agent.act(
                    obs[agent.agent_id], action_space=action_space)
                if type(action) == int:
                    action = [action] + [0, 0]
                assert (type(action) == list)
                return action
            else:
                return [constants.Action.Stop.value, 0, 0]

        ret = []
        actions={}

        #execute in random order
        agent_order=[0,1,2]
        random.shuffle(agent_order)

        for idx in agent_order :
            if is_communicative:
                actions[idx]=act_with_communication(agents[idx])
            else:
                actions[idx]=act_ex_communication(agents[idx])

        for i in [0,1,2]:
            ret.append(actions[i])
        return ret

    def get_ally_enemies_0based(self, agent_object):
        aa_teammate_index = agent_object._character.teammate.value - 10
        aa_enemy_indexes = [en.value - 10 for en in agent_object._character.enemies]

        return agent_object._character.agent_id, aa_teammate_index, aa_enemy_indexes


    def step(self,actions,
             curr_board,
             curr_agents,
             curr_bombs,
             curr_items,
             curr_flames,
             max_blast_strength=10):
        board_size = len(curr_board)

        initial_board = copy.deepcopy(curr_board)

        # Tick the flames. Replace any dead ones with passages. If there is an
        # item there, then reveal that item.
        flames = []
        for flame in curr_flames:
            position = flame.position
            if flame.is_dead():
                item_value = curr_items.get(position)
                if item_value:
                    del curr_items[position]
                else:
                    item_value = constants.Item.Passage.value
                curr_board[position] = item_value
            else:
                flame.tick()
                flames.append(flame)
        curr_flames = flames

        # Redraw all current flames
        # Multiple flames may share a position and the map should contain
        # a flame until all flames are dead to avoid issues with bomb
        # movements and explosions.
        for flame in curr_flames:
            curr_board[flame.position] = constants.Item.Flames.value

        # Step the living agents and moving bombs.
        # If two agents try to go to the same spot, they should bounce back to
        # their previous spots. This is complicated with one example being when
        # there are three agents all in a row. If the one in the middle tries
        # to go to the left and bounces with the one on the left, and then the
        # one on the right tried to go to the middle one's position, she should
        # also bounce. A way of doing this is to gather all the new positions
        # before taking any actions. Then, if there are disputes, correct those
        # disputes iteratively.
        # Additionally, if two agents try to switch spots by moving into each
        # Figure out desired next position for alive agents
        alive_agents = [agent for agent in curr_agents if agent.is_alive]
        desired_agent_positions = [agent.position for agent in alive_agents]

        for num_agent, agent in enumerate(alive_agents):
            position = agent.position
            # We change the curr_board here as a safeguard. We will later
            # update the agent's new position.
            curr_board[position] = constants.Item.Passage.value
            action = actions[agent.agent_id]

            # RC: track all attempted actions here
            if self._tracker or True:
                self._track_agent_actions_attempted[agent.agent_id][ action ]+=1
            #print(self._track_agent_actions_attempted)

            if action == constants.Action.Stop.value:
                self._track_agent_actions_exec[agent.agent_id][ constants.Action.Stop.value ]+=1
                pass
            elif action == constants.Action.Bomb.value:
                position = agent.position
                if not utility.position_is_bomb(curr_bombs, position):
                    bomb = agent.maybe_lay_bomb()
                    if bomb:
                        # succeeding in bombing
                        self._track_agent_actions_exec[agent.agent_id][constants.Action.Bomb.value] += 1
                        curr_bombs.append(bomb)
                    else:
                        # failed to bomb
                        self._track_agent_actions_invalid[agent.agent_id][constants.Action.Bomb.value] += 1
                        self._track_agent_actions_invalid_bomb[agent.agent_id] += 1
                        if DEBUG_INVALID:
                            print('FWDMOD invalid: bomb')

            else:
                vld = utility.is_valid_direction(curr_board, position, action)
                if vld:
                    desired_agent_positions[num_agent] = agent.get_next_position(action)
                    self._track_agent_actions_exec[agent.agent_id][action] += 1
                else:
                    self._track_agent_actions_invalid[agent.agent_id][action] += 1
                    self._track_agent_actions_invalid_move[agent.agent_id] += 1
                    if DEBUG_INVALID:
                        print('FWDMOD invalid: move',action)

        #print(self._track_agent_actions_invalid)

        # Gather desired next positions for moving bombs. Handle kicks later.
        desired_bomb_positions = [bomb.position for bomb in curr_bombs]

        for num_bomb, bomb in enumerate(curr_bombs):
            curr_board[bomb.position] = constants.Item.Passage.value
            if bomb.is_moving():
                desired_position = utility.get_next_position(
                    bomb.position, bomb.moving_direction)
                if utility.position_on_board(curr_board, desired_position) \
                   and not utility.position_is_powerup(curr_board, desired_position) \
                   and not utility.position_is_wall(curr_board, desired_position):
                    desired_bomb_positions[num_bomb] = desired_position

        # Position switches:
        # Agent <-> Agent => revert both to previous position.
        # Bomb <-> Bomb => revert both to previous position.
        # Agent <-> Bomb => revert Bomb to previous position.
        crossings = {}

        def crossing(current, desired):
            '''Checks to see if an agent is crossing paths'''
            current_x, current_y = current
            desired_x, desired_y = desired
            if current_x != desired_x:
                assert current_y == desired_y
                return ('X', min(current_x, desired_x), current_y)
            assert current_x == desired_x
            return ('Y', current_x, min(current_y, desired_y))

        for num_agent, agent in enumerate(alive_agents):
            if desired_agent_positions[num_agent] != agent.position:
                desired_position = desired_agent_positions[num_agent]
                border = crossing(agent.position, desired_position)
                if border in crossings:
                    # Crossed another agent - revert both to prior positions.
                    desired_agent_positions[num_agent] = agent.position
                    num_agent2, _ = crossings[border]
                    desired_agent_positions[num_agent2] = alive_agents[
                        num_agent2].position
                    # TODO: add jostle score
                    #print('JOSTLE')
                    self._track_agent_actions_extra[num_agent]['jostle'] += 1
                    self._track_agent_actions_extra[num_agent2]['jostle'] += 1
                else:
                    crossings[border] = (num_agent, True)

        for num_bomb, bomb in enumerate(curr_bombs):
            if desired_bomb_positions[num_bomb] != bomb.position:
                desired_position = desired_bomb_positions[num_bomb]
                border = crossing(bomb.position, desired_position)
                if border in crossings:
                    # Crossed - revert to prior position.
                    desired_bomb_positions[num_bomb] = bomb.position
                    num, is_agent = crossings[border]
                    if not is_agent:
                        # Crossed bomb - revert that to prior position as well.
                        desired_bomb_positions[num] = curr_bombs[num].position
                else:
                    crossings[border] = (num_bomb, False)

        # Deal with multiple agents or multiple bomb collisions on desired next
        # position by resetting desired position to current position for
        # everyone involved in the collision.
        agent_occupancy = defaultdict(int)
        bomb_occupancy = defaultdict(int)
        for desired_position in desired_agent_positions:
            agent_occupancy[desired_position] += 1
        for desired_position in desired_bomb_positions:
            bomb_occupancy[desired_position] += 1

        # Resolve >=2 agents or >=2 bombs trying to occupy the same space.
        change = True
        while change:
            change = False
            for num_agent, agent in enumerate(alive_agents):
                desired_position = desired_agent_positions[num_agent]
                curr_position = agent.position
                # Either another agent is going to this position or more than
                # one bomb is going to this position. In both scenarios, revert
                # to the original position.
                if desired_position != curr_position and \
                      (agent_occupancy[desired_position] > 1 or bomb_occupancy[desired_position] > 1):
                    desired_agent_positions[num_agent] = curr_position
                    agent_occupancy[curr_position] += 1
                    change = True

            for num_bomb, bomb in enumerate(curr_bombs):
                desired_position = desired_bomb_positions[num_bomb]
                curr_position = bomb.position
                if desired_position != curr_position and \
                      (bomb_occupancy[desired_position] > 1 or agent_occupancy[desired_position] > 1):
                    desired_bomb_positions[num_bomb] = curr_position
                    bomb_occupancy[curr_position] += 1
                    change = True

        # Handle kicks.
        agent_indexed_by_kicked_bomb = {}
        kicked_bomb_indexed_by_agent = {}
        delayed_bomb_updates = []
        delayed_agent_updates = []

        # Loop through all bombs to see if they need a good kicking or cause
        # collisions with an agent.
        for num_bomb, bomb in enumerate(curr_bombs):
            desired_position = desired_bomb_positions[num_bomb]

            if agent_occupancy[desired_position] == 0:
                # There was never an agent around to kick or collide.
                continue

            agent_list = [
                (num_agent, agent) for (num_agent, agent) in enumerate(alive_agents) \
                if desired_position == desired_agent_positions[num_agent]]
            if not agent_list:
                # Agents moved from collision.
                continue

            # The agent_list should contain a single element at this point.
            assert (len(agent_list) == 1)
            num_agent, agent = agent_list[0]

            if desired_position == agent.position:
                # Agent did not move
                if desired_position != bomb.position:
                    # Bomb moved, but agent did not. The bomb should revert
                    # and stop.
                    delayed_bomb_updates.append((num_bomb, bomb.position))
                continue

            # NOTE: At this point, we have that the agent in question tried to
            # move into this position.
            if not agent.can_kick:
                # If we move the agent at this point, then we risk having two
                # agents on a square in future iterations of the loop. So we
                # push this change to the next stage instead.
                delayed_bomb_updates.append((num_bomb, bomb.position))
                delayed_agent_updates.append((num_agent, agent.position))
                continue

            # Agent moved and can kick - see if the target for the kick never had anyhing on it
            direction = constants.Action(actions[agent.agent_id])
            target_position = utility.get_next_position(desired_position,
                                                        direction)
            if utility.position_on_board(curr_board, target_position) and \
                       agent_occupancy[target_position] == 0 and \
                       bomb_occupancy[target_position] == 0 and \
                       not utility.position_is_powerup(curr_board, target_position) and \
                       not utility.position_is_wall(curr_board, target_position):
                # Ok to update bomb desired location as we won't iterate over it again here
                # but we can not update bomb_occupancy on target position and need to check it again
                # However we need to set the bomb count on the current position to zero so
                # that the agent can stay on this position.
                bomb_occupancy[desired_position] = 0
                delayed_bomb_updates.append((num_bomb, target_position))
                agent_indexed_by_kicked_bomb[num_bomb] = num_agent
                kicked_bomb_indexed_by_agent[num_agent] = num_bomb
                bomb.moving_direction = direction

                self._track_agent_actions_extra[agent.agent_id]['kick']+=1
                # Bombs may still collide and we then need to reverse bomb and agent ..
            else:
                delayed_bomb_updates.append((num_bomb, bomb.position))
                delayed_agent_updates.append((num_agent, agent.position))

        for (num_bomb, bomb_position) in delayed_bomb_updates:
            desired_bomb_positions[num_bomb] = bomb_position
            bomb_occupancy[bomb_position] += 1
            change = True

        for (num_agent, agent_position) in delayed_agent_updates:
            desired_agent_positions[num_agent] = agent_position
            agent_occupancy[agent_position] += 1
            change = True

        while change:
            change = False
            for num_agent, agent in enumerate(alive_agents):
                desired_position = desired_agent_positions[num_agent]
                curr_position = agent.position
                # Agents and bombs can only share a square if they are both in their
                # original position (Agent dropped bomb and has not moved)
                if desired_position != curr_position and \
                      (agent_occupancy[desired_position] > 1 or bomb_occupancy[desired_position] != 0):
                    # Late collisions resulting from failed kicks force this agent to stay at the
                    # original position. Check if this agent successfully kicked a bomb above and undo
                    # the kick.
                    if num_agent in kicked_bomb_indexed_by_agent:
                        num_bomb = kicked_bomb_indexed_by_agent[num_agent]
                        bomb = curr_bombs[num_bomb]
                        desired_bomb_positions[num_bomb] = bomb.position
                        bomb_occupancy[bomb.position] += 1
                        del agent_indexed_by_kicked_bomb[num_bomb]
                        del kicked_bomb_indexed_by_agent[num_agent]
                    desired_agent_positions[num_agent] = curr_position
                    agent_occupancy[curr_position] += 1
                    change = True

            for num_bomb, bomb in enumerate(curr_bombs):
                desired_position = desired_bomb_positions[num_bomb]
                curr_position = bomb.position

                # This bomb may be a boomerang, i.e. it was kicked back to the
                # original location it moved from. If it is blocked now, it
                # can't be kicked and the agent needs to move back to stay
                # consistent with other movements.
                if desired_position == curr_position and num_bomb not in agent_indexed_by_kicked_bomb:
                    continue

                bomb_occupancy_ = bomb_occupancy[desired_position]
                agent_occupancy_ = agent_occupancy[desired_position]
                # Agents and bombs can only share a square if they are both in their
                # original position (Agent dropped bomb and has not moved)
                if bomb_occupancy_ > 1 or agent_occupancy_ != 0:
                    desired_bomb_positions[num_bomb] = curr_position
                    bomb_occupancy[curr_position] += 1
                    num_agent = agent_indexed_by_kicked_bomb.get(num_bomb)
                    if num_agent is not None:
                        agent = alive_agents[num_agent]
                        desired_agent_positions[num_agent] = agent.position
                        agent_occupancy[agent.position] += 1
                        del kicked_bomb_indexed_by_agent[num_agent]
                        del agent_indexed_by_kicked_bomb[num_bomb]
                    change = True

        for num_bomb, bomb in enumerate(curr_bombs):
            if desired_bomb_positions[num_bomb] == bomb.position and \
               not num_bomb in agent_indexed_by_kicked_bomb:
                # Bomb was not kicked this turn and its desired position is its
                # current location. Stop it just in case it was moving before.
                bomb.stop()
            else:
                # Move bomb to the new position.
                # NOTE: We already set the moving direction up above.
                bomb.position = desired_bomb_positions[num_bomb]

        PRINT_AMMO = False
        for num_agent, agent in enumerate(alive_agents):
            if PRINT_AMMO:
                print(agent._character.ammo,agent._character.start_ammo,agent._character.delta_ammo)
            if desired_agent_positions[num_agent] != agent.position:
                agent.move(actions[agent.agent_id])
                if utility.position_is_powerup(curr_board, agent.position):
                    if constants.Item(curr_board[agent.position]) == constants.Item.Kick:
                        if not agent.can_kick:
                            self._track_agent_actions_extra[agent.agent_id]['get_kick'] += 1

                    agent.pick_up(
                        constants.Item(curr_board[agent.position]),
                        max_blast_strength=max_blast_strength)

                    if self._tracker:
                        it = constants.Item(curr_board[agent.position])
                        self._track_agent_actions_extra[agent.agent_id]['pu_all']+=1
                        if it==constants.Item.ExtraBomb:
                            self._track_agent_actions_extra[agent.agent_id]['pu_am']+=1
                        if it==constants.Item.Kick:
                            self._track_agent_actions_extra[agent.agent_id]['pu_kick']+=1
                        if it==constants.Item.IncrRange:
                            self._track_agent_actions_extra[agent.agent_id]['pu_rng']+=1

        if PRINT_AMMO:
            print("")

        # Explode bombs.
        exploded_map = np.zeros_like(curr_board)
        exploded_map_killer = np.full_like(curr_board,-1)
        # NOTE: exploded_map_killer shows who laid the bomb that caused this flame.
        # but if bomb A caused this bomb B to go off, bomb B bomber is called the killer here.
        # exploded_map_killer needs to be persistent across steps... its not yet

        has_new_explosions = False

        # is it possible to assign credit for an explosion to a specific agent?
        #

        for bomb in curr_bombs:
            bomb.tick()
            if bomb.exploded():
                has_new_explosions = True
            elif curr_board[bomb.position] == constants.Item.Flames.value:
                bomb.fire()
                has_new_explosions = True

                # [RC] bomb caused new explosion
                if self._tracker:
                    #self._track_details['extra_bombs'].append(1)
                    pass

        # Chain the explosions.
        while has_new_explosions:
            next_bombs = []
            has_new_explosions = False
            for bomb in curr_bombs:
                if not bomb.exploded():
                    next_bombs.append(bomb)
                    continue

                bomb.bomber.incr_ammo()
                for _, indices in bomb.explode().items():
                    for r, c in indices:
                        if not all(
                            [r >= 0, c >= 0, r < board_size, c < board_size]):
                            break
                        if curr_board[r][c] == constants.Item.Rigid.value:
                            # flame blocked by rigid
                            break
                        exploded_map[r][c] = 1
                        killer_agent_id = bomb.bomber.agent_id
                        exploded_map_killer[r][c]=killer_agent_id
                        if curr_board[r][c] == constants.Item.Wood.value:
                            if self._tracker:
                                self._track_agent_actions_extra[killer_agent_id]['wood_burn'] += 1
                            break

            curr_bombs = next_bombs
            for bomb in curr_bombs:
                if bomb.in_range(exploded_map):
                    bomb.fire()
                    has_new_explosions = True

                    # [RC] bomb caused new explosion
                    if self._tracker:
                        #self._track_details['extra_bombs'].append(1)
                        #not sure how to track who caused this
                        pass

        # Update the board's bombs.
        for bomb in curr_bombs:
            curr_board[bomb.position] = constants.Item.Bomb.value

        # Update the board's flames.
        flame_positions = np.where(exploded_map == 1)
        for row, col in zip(flame_positions[0], flame_positions[1]):
            life = 2
            curr_flames.append(characters.Flame((row, col), life, exploded_map_killer[row][col])  )
        for flame in curr_flames:
            curr_board[flame.position] = constants.Item.Flames.value


        # Kill agents on flames. Otherwise, update position on curr_board.
        for agent in alive_agents:
            if curr_board[agent.position] == constants.Item.Flames.value:
                # mark death

                self._track_agent_actions_extra[agent.agent_id]['die'] += 1
                #print(' x x x  x x x  x x x  x x x  x x x  x x x  x x x  ----- mark death',agent.agent_id)
                #pp( self._track_agent_actions_extra )
                #print(' --------- ')

                killed_agent = agent

                # give all living opponents death bounty / teammate death penalty
                for aa in alive_agents:
                    if aa.agent_id != killed_agent.agent_id:
                        self_id, aa_teammate_index, aa_enemy_indexes = self.get_ally_enemies_0based( aa )

                        if killed_agent.agent_id == aa_teammate_index or killed_agent.agent_id==self_id:
                            self._track_agent_actions_extra[aa.agent_id]['deaths_ally'] += 1
                        elif killed_agent.agent_id in aa_enemy_indexes:
                            self._track_agent_actions_extra[aa.agent_id]['deaths_enemy'] += 1

                killer_agent_id = None
                for flame in curr_flames:
                    # THIS agent is dying in the flames right now
                    if flame.position == agent.position:
                        killer_agent_id = flame._causer
                        break

                # try to find the killer
                killer_agent = None
                if killer_agent_id:
                    for agent_search in alive_agents:
                        if agent_search._character.agent_id == killer_agent_id:
                            killer_agent = agent_search
                            break

                try:
                    if killer_agent:
                        # assign kill credit
                        self._track_agent_actions_extra[killer_agent_id]['kill'] += 1

                        # determine enemies/allies of killer
                        # agent died.  Find out agent's teammates and enemies.
                        self_id, killed_teammate_index, killed_enemy_indexes = self.get_ally_enemies_0based(agent)

                        if killer_agent_id == killed_teammate_index:
                            self._track_agent_actions_extra[killer_agent_id]['kill_ally'] += 1

                        elif killer_agent_id in killed_enemy_indexes:
                            self._track_agent_actions_extra[killer_agent_id]['kill_enemy'] += 1

                        elif killer_agent_id == agent.agent_id:
                            self._track_agent_actions_extra[killer_agent_id]['kill_self'] += 1

                        else:
                            print("strange case")
                            sys.exit(1)


                except Exception as e:
                    print(e)
                    print('killer tracking failed',killer_agent_id,agent.position)
                    sys.exit(1)

                    #print('killermap',exploded_map_killer)
                    ''' Expect failure of 
                    killer tracking failed 255 (8, 8)
killermap [[255 255 255 255 255 255 255 255 255 255 255]
 [255 255 255 255 255 255 255 255 255 255 255]
 [255 255 255 255 255 255 255 255 255 255 255]
 [255 255 255 255 255 255 255 255 255 255 255]
 [255 255 255 255 255 255 255 255 255 255 255]
 [255 255 255 255 255 255 255 255 255 255 255]
 [255 255 255 255 255 255 255 255 255 255 255]
 [255 255 255 255 255 255 255 255 255 255 255]
 [255 255 255 255 255 255 255 255 255 255 255]
 [255 255 255 255 255 255 255 255 255 255 255]
 [255 255 255 255 255 255 255 255 255 255 255]]

                    '''
                    pass
                PRINT_DEATH=False
                if PRINT_DEATH and agent.agent_id==0:
                    print('DIE',agent.agent_id,'ACITON:',actions[agent.agent_id])
                    input('See death:')
                agent.die()
            else:
                curr_board[agent.position] = utility.agent_value(agent.agent_id)

        self._print_tracking()

        return curr_board, curr_agents, curr_bombs, curr_items, curr_flames

    @staticmethod
    def make_bomb_maps(bombs,position,_is_partially_observable,agent_view_size,board_size):
        ''' Makes an array of an agents bombs and the bombs attributes '''
        blast_strengths = np.zeros((board_size, board_size))
        life = np.zeros((board_size, board_size))

        for bomb in bombs:
            x, y = bomb.position
            if not _is_partially_observable \
               or ForwardModel.in_view_range(position, x, y,agent_view_size):
                blast_strengths[(x, y)] = bomb.blast_strength
                life[(x, y)] = bomb.life
        return blast_strengths, life


    @staticmethod
    def in_view_range(position, v_row, v_col, agent_view_size):
        '''Checks to see if a tile is in an agents viewing area'''
        row, col = position
        return all([
            row >= v_row - agent_view_size, row <= v_row + agent_view_size,
            col >= v_col - agent_view_size, col <= v_col + agent_view_size
        ])


    def get_observations(self, curr_board, agents, bombs,
                         is_partially_observable, agent_view_size, 
                         game_type, game_env):
        """Gets the observations as an np.array of the visible squares.

        The agent gets to choose whether it wants to keep the fogged part in
        memory.
        """
        board_size = len(curr_board)

        attrs = [
            'position', 'blast_strength', 'can_kick', 'teammate', 'ammo',
            'enemies'
        ]
        alive_agents = [
            utility.agent_value(agent.agent_id)
            for agent in agents
            if agent.is_alive
        ]

        observations = []

        # make one for every agent
        for agent in agents:
            agent_obs = {'alive': alive_agents}
            board = curr_board
            if is_partially_observable:
                board = board.copy()
                for row in range(board_size):
                    for col in range(board_size):
                        pos = agent.position
                        if not ForwardModel.in_view_range(pos, row, col,agent_view_size):
                            board[row, col] = constants.Item.Fog.value
            agent_obs['board'] = board
            bomb_blast_strengths, bomb_life = self.make_bomb_maps(bombs,agent.position,is_partially_observable,agent_view_size,board_size=board_size)
            agent_obs['bomb_blast_strength'] = bomb_blast_strengths
            agent_obs['bomb_life'] = bomb_life
            agent_obs['game_type'] = game_type.value
            agent_obs['game_env'] = game_env

            for attr in attrs:
                assert hasattr(agent, attr)
                agent_obs[attr] = getattr(agent, attr)
            observations.append(agent_obs)

        return observations



    def get_observations_complete(self, curr_board, agents, bombs,
                         is_partially_observable, agent_view_size,
                         game_type, game_env):
        """
        Include whole board
        """
        board_size = len(curr_board)

        alive_agents = [
            utility.agent_value(agent.agent_id)
            for agent in agents
            if agent.is_alive
        ]

        # make one for every agent
        global_obs = {'alive': alive_agents}
        board = curr_board
        global_obs['board'] = board
        bomb_blast_strengths, bomb_life = self.make_bomb_maps(bombs,None,False,agent_view_size=10,board_size=board_size)
        global_obs['bomb_blast_strength'] = bomb_blast_strengths
        global_obs['bomb_life'] = bomb_life
        global_obs['game_type'] = game_type.value
        global_obs['game_env'] = game_env
        # do need to address teams somehow?

        return global_obs



    def get_done(self,agents, step_count, max_steps, game_type, training_agent):
        alive = [agent for agent in agents if agent.is_alive]
        alive_ids = sorted([agent.agent_id for agent in alive])
        t_verbose=False
        if step_count >= max_steps:
            if t_verbose: print('TERM: max steps')
            return True
        elif game_type == constants.GameType.FFA:
            if training_agent is not None and training_agent not in alive_ids  and self._end_if_training_agent_dies:
                if t_verbose: print('TERM: training agent died')
                return True
            return len(alive) <= 1
        elif any([
                len(alive_ids) <= 1,
                alive_ids == [0, 2],
                alive_ids == [1, 3],
        ]):
            if t_verbose: print('TERM: Team mode, and a whole team died')
            return True
        return False

    @staticmethod
    def get_info(done, rewards, game_type, agents):
        alive = [agent for agent in agents if agent.is_alive]
        alive_ids = [agent.agent_id for agent in agents if agent.is_alive]

        if game_type == constants.GameType.FFA:
            if done:
                if len(alive) != 1:
                    # Either we have more than 1 alive (reached max steps) or
                    # we have 0 alive (last agents died at the same time).
                    return {
                        'result': constants.Result.Tie,
                        'alive': alive_ids
                    }
                else:
                    return {
                        'result': constants.Result.Win,
                        'winners': [num for num, reward in enumerate(rewards) \
                                    if reward == 1],
                        'alive': alive_ids
                    }
            else:
                return {
                    'result': constants.Result.Incomplete,
                    'alive': alive_ids
                }
        elif done:
            # We are playing a team game.
            if rewards == [-1] * 4:
                return {
                    'result': constants.Result.Tie,
                    'alive': alive_ids
                }
            else:
                return {
                    'result': constants.Result.Win,
                    'winners': [num for num, reward in enumerate(rewards) \
                                if reward == 1],
                    'alive': alive_ids
                }
        else:
            return {
                'result': constants.Result.Incomplete,
                'alive': alive_ids
            }

    def get_rewards_shaped(self, agents, game_type, step_count, max_steps):
        gamescore_reward = self.get_rewards_standard(agents, game_type, step_count, max_steps)


        reward_systems={}

        def get_rs():
            rs= \
            { 'R_FACTOR_TICK_SURVIVAL' : 0.0,
                'R_FACTORS_EXTRA':{'kick':0.0,
                                   'kill':0.0,'kill_ally':0.0,'kill_enemy':0.0,'kill_self':0.0,
                                   'deaths_enemy': 0, 'deaths_ally': 0,
                                   'die':0.0,
                                   'jostle':0.0,
                                   'pu_all':0.0,'pu_kick':0.0,'pu_am':0,'pu_rng':0,
                                   'wood_burn':0.0 },
                'R_FACTOR_INVALID':0.00,
                'R_FACTOR_CLOCKWISE':0.00,
                'R_FACTOR_INVALID_MOVE':0.00,
                'R_FACTOR_INVALID_BOMB':0.00,
                'R_FACTOR_ATTEMPTS':[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ],
                'R_FACTOR_GAMESCORE' : 0.0,
            }
            return rs

        rs={}
        rs['zero'] = get_rs()

        rs['std'] = get_rs()
        rs['std']['R_FACTOR_GAMESCORE']=1.0

        #rs['clockwise']['R_FACTOR_CLOCKWISE']=0.001

        rs['jostler'] = get_rs()
        rs['jostler']['R_FACTORS_EXTRA']['jostle'] = 0.01

        rs['anti-jostler'] = get_rs()
        rs['anti-jostler']['R_FACTORS_EXTRA']['jostle'] = -0.005

        rs['survival-time'] = get_rs()
        rs['survival-time']['R_FACTOR_TICK_SURVIVAL'] = 0.001

        rs['valid_anxious'] = get_rs()
        rs['valid_anxious']['R_FACTOR_INVALID'] = -0.002
        rs['valid_anxious']['R_FACTOR_TICK_SURVIVAL'] = 0.001
        rs['valid_anxious']['R_FACTOR_ATTEMPTS'][0] = -0.001

        rs['valid'] = get_rs()
        rs['valid']['R_FACTOR_INVALID'] = -0.002

        rs['validmove'] = get_rs()
        rs['validmove']['R_FACTOR_INVALID_MOVE'] = -0.002

        rs['bombman'] = get_rs()
        rs['bombman']['R_FACTOR_ATTEMPTS'][5] = 0.001

        rs['murder'] = get_rs()
        rs['murder']['R_FACTORS_EXTRA']['kill_enemy'] = 0.25
        rs['murder']['R_FACTORS_EXTRA']['deaths_enemy'] = 0.25
        rs['murder']['R_FACTORS_EXTRA']['kill_ally'] = -0.125
        rs['murder']['R_FACTORS_EXTRA']['deaths_ally'] = -0.125
        rs['murder']['R_FACTORS_EXTRA']['die'] = -0.125

        rs['theydie-team'] = get_rs()
        rs['theydie-team']['R_FACTORS_EXTRA']['deaths_enemy'] = 0.5
        rs['theydie-team']['R_FACTORS_EXTRA']['deaths_ally'] = -0.25
        rs['theydie-team']['R_FACTORS_EXTRA']['die'] = -0.25

        rs['theydie-ffa'] = get_rs()
        rs['theydie-ffa']['R_FACTORS_EXTRA']['deaths_enemy'] = 0.33
        rs['theydie-ffa']['R_FACTORS_EXTRA']['deaths_ally'] = -0.16
        rs['theydie-ffa']['R_FACTORS_EXTRA']['die'] = -0.16

        rs['getkick'] = get_rs()
        rs['getkick']['R_FACTORS_EXTRA']['get_kick'] = 1.0

        rs['kickcool'] = get_rs()
        rs['kickcool']['R_FACTORS_EXTRA']['get_kick'] = 0.05
        rs['kickcool']['R_FACTORS_EXTRA']['pu_all'] = 0.01
        rs['kickcool']['R_FACTORS_EXTRA']['kick'] = 0.005

        rs['kicker'] = get_rs()
        rs['kicker']['R_FACTORS_EXTRA']['kick'] = 0.005

        # .5 by kills, .1 by woodburn and powerups, 0.1 by bombing?
        # std + muder + kickcool

        rs['woodburn'] = get_rs()
        rs['woodburn']['R_FACTORS_EXTRA']['wood_burn'] = 0.05


        rs['pueater'] = get_rs()
        rs['pueater']['R_FACTORS_EXTRA']['pu_all'] = 0.1




        def get_subrewards( sr_label, reward_system, agent_id ):
            #print(" SUBREWARD:",sr_label)

            r = reward_system
            ag = agent_id

            # get counts of various events
            attempt=self._track_agent_actions_attempted[ag]
            exec=self._track_agent_actions_exec[ag]
            invalid=self._track_agent_actions_invalid[ag]
            invalid_move=self._track_agent_actions_invalid_move[ag]
            invalid_bomb=self._track_agent_actions_invalid_bomb[ag]
            extra=self._track_agent_actions_extra[ag]

            #if True: print(r['R_FACTORS_EXTRA'])

            r_extra = 0.0
            for k in r['R_FACTORS_EXTRA'].keys():
                r_extra_delta = r['R_FACTORS_EXTRA'][k] * extra[k]
                #print ( ' Extra subterm ',k,'multiplier',extra[k],'reward system value',r['R_FACTORS_EXTRA'][k],'delta',r_extra_delta )
                r_extra += r_extra_delta
            #print ( ' Final Extra Term',r_extra )

            r_invalid=0
            for ind in range(0,len(invalid)):
                r_invalid += invalid[ind] * r['R_FACTOR_INVALID']

            r_invalid_move = self._track_agent_actions_invalid_move[ag] * r['R_FACTOR_INVALID_MOVE']
            r_invalid_bomb = self._track_agent_actions_invalid_bomb[ag] * r['R_FACTOR_INVALID_BOMB']

            r_attempt=0
            for ind in range(0,len(invalid)):
                r_attempt += attempt[ind] * r['R_FACTOR_ATTEMPTS'][ind]

            r_shaped = 0.0
            if agents[ag]._character.is_alive:
                r_shaped += r['R_FACTOR_TICK_SURVIVAL']

            if agents[ag]._character.is_alive or agents[ag]._character.was_alive:
                #print('Character is/was alive')
                r_shaped += r_extra + r_invalid + r_attempt + r_invalid_move + r_invalid_bomb
                #print(' r_shaped',r_shaped )
            #else: print('Character NOT is/was alive')

            r_total = r_shaped  +  r['R_FACTOR_GAMESCORE'] * gamescore_reward[ag]
            #print(' r_total', r_total)

            return r_total


        # 0.5*std + 0.25*murder + 0.25*kickcool
        NUM_AGENTS = 4
        r_total = [0.0] * NUM_AGENTS

        '''
        #sub_rewards_factors={ ('survival-time',0.2),('std',0.4),('woodburn',0.2),('theydie',0.2), }
        #sub_rewards_factors={ ('survival-time',0.0),('std',0.2),('woodburn',0.4),('theydie',0.3),('woodburn',0.4) }
        #sub_rewards_factors={ ('kickcool',0.6),('woodburn',0.4), }
        #sub_rewards_factors={ ('kickcool',0.3),('woodburn',0.3),('std',0.4), }

        #rew_str = "0.25*survival-time+0.5*valid_anxious+0.05*std"


        #rew_str = "0.5*survival-time"
        #rew_str = "0.2*woodburn+0.2*std+0.2*kickcool+0.2*bombman+0.1*valid_anxious"

        #rew_str1 = "1.0*bombman+0.2*woodburn+0.0*valid_anxious+0.1*survival-time+0.05*std"
        #rew_str1 = "0.0*bombman+1.0*woodburn+0.0*valid_anxious+0.1*survival-time+0.05*std"
        rew_str1 = "0.3*kickcool+1.0*woodburn+0.0*valid_anxious+0.5*survival-time+0.05*std+0.1*theydie"
        sub_rewards_factors1 = parse_reward_string(rew_str1)
        rew_str2 = "1.0*bombman+0.2*woodburn+0.0*valid_anxious+0.1*survival-time"
        sub_rewards_factors2 = parse_reward_string(rew_str2)
        rew_12_mix_ratio=0.0        # 0: all rew1 , 1.0: all rew2
        '''

        sub_rewards_factors = pomsettings.pomset.args.reward1

        # this parsing and printing happens on every single step....

        #print('sub_rewards_factors',sub_rewards_factors)
        ag_subrewards=defaultdict(float)

        for ag in range(0, len(agents)):
            #print(' ---------------------- AGENT REWARD ',ag)

            if agents[ag]._character.is_alive:
                agents[ag]._character.was_alive=True

            for sr_label, sr_ratio in sub_rewards_factors:
                subr = get_subrewards( sr_label,rs[sr_label], ag)
                ag_subrewards[sr_label] = subr # cache just cause

                #print('ag_subrewards',sr_label,ag_subrewards[sr_label])
                delta = subr * sr_ratio

                #print('subr',subr,'sr_ratio',sr_ratio,'delta',delta)

                r_total[ag] += delta

            if not agents[ag]._character.is_alive and agents[ag]._character.was_alive:
                agents[ag]._character.was_alive=False


        #print(r_total)
        if 0:
            print('Invalid:',self._track_agent_actions_invalid[0])
            print('Attempted:',self._track_agent_actions_attempted[0])
            print('Exec:',self._track_agent_actions_exec[0])
            print('Extra:',self._track_agent_actions_extra[0])
            print('r_total:', r_total)
            print('--')
            import time
            #time.sleep(1)

        self._reset_tracking()

        #return gamescore_reward
        return r_total

    def get_rewards_standard(self, agents, game_type, step_count, max_steps):

        def any_lst_equal(lst, values):
            '''Checks if list are equal'''
            return any([lst == v for v in values])

        alive_agents = [num for num, agent in enumerate(agents) \
                        if agent.is_alive]
        r_verbose=False
        if game_type == constants.GameType.FFA:
            #if r_verbose: print('FFA rewards')
            if len(alive_agents) == 1:
                # An agent won. Give them +1, others -1.
                if r_verbose: print('Single agent_win')
                return [2 * int(agent.is_alive) - 1 for agent in agents]
            elif step_count >= max_steps:
                # Game is over from time. Everyone gets -1.
                if r_verbose: print('timeout. all agents lose')
                return [-1] * 4
            else:
                # Game running: 0 for alive, -1 for dead.
                #if r_verbose: print('in progress...')
                return [int(agent.is_alive) - 1 for agent in agents]
        else:
            # We are playing a team game.
            # if r_verbose: print('Team rewards')

            if any_lst_equal(alive_agents, [[0, 2], [0], [2]]):
                # Team [0, 2] wins.
                if r_verbose: print('Team 0 win')
                return [1, -1, 1, -1]
            elif any_lst_equal(alive_agents, [[1, 3], [1], [3]]):
                # Team [1, 3] wins.
                if r_verbose: print('Team 1 win')
                return [-1, 1, -1, 1]
            elif step_count >= max_steps:
                # Game is over by max_steps. All agents tie.
                if r_verbose: print('Timeout: both teams lose')
                return [-1] * 4
            elif len(alive_agents) == 0:
                # Everyone's dead. All agents tie.
                if r_verbose: print('All dead')
                return [-1] * 4
            else:
                # No team has yet won or lost.
                return [0] * 4
