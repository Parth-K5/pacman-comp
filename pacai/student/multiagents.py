import typing

import pacai.agents.greedy
import pacai.agents.minimax
import pacai.core.action
import pacai.core.gamestate

class ReflexAgent(pacai.agents.greedy.GreedyAgent):
    """
    A simple agent based on pacai.agents.greedy.GreedyAgent.

    You job is to make this agent better (it is pretty bad right now).
    You can change whatever you want about it,
    but it should still be a child of pacai.agents.greedy.GreedyAgent
    and be a "reflex" agent.
    This means that it shouldn't do any formal planning or searching,
    instead it should just look at the state of the game and try to make a good choice in the moment.
    You can make a great agent just by implementing a custom evaluate_state() method
    (and maybe add to the constructor if you want).
    """

    def __init__(self, **kwargs: typing.Any) -> None:
        super().__init__(**kwargs)

    def evaluate_state(self,
                       state: pacai.core.gamestate.GameState,
                       action: pacai.core.action.Action | None = None,
                       **kwargs: typing.Any) -> float:
        """
        Evaluate a hypothetical next state.
        """
        pacman_pos = state.get_agent_position(0)
        if pacman_pos is None:
            return -float("inf")

        value = float(state.score) * 10.0

        try:
            legal_from_pos = state.get_legal_actions(pacman_pos)
            value += float(len(legal_from_pos)) * 1.0
        except Exception:
            pass

        if action is not None and action == pacai.core.action.STOP:
            value -= 5.0

        last_action = state.get_last_agent_action(0)
        if (last_action is not None) and (action is not None):
            rev = state.get_reverse_action(last_action)
            if (rev is not None) and (action == rev):
                value -= 4.0

        for agent_idx in state.get_agent_indexes():
            if agent_idx == 0:
                continue
            other_pos = state.get_agent_position(agent_idx)
            if other_pos is None:
                continue

            dist = abs(pacman_pos.row - other_pos.row) + abs(pacman_pos.col - other_pos.col)

            if dist <= 1:
                value -= 1000.0
            else:
                value -= 10.0 / float(dist)

        return float(value)
            

class MyMinimaxLikeAgent(pacai.agents.minimax.MinimaxLikeAgent):
    """
    An agent that implements all the required methods for the minimax family of algorithms.
    Default implementations are supplied, so the agent should run right away,
    but it will not be very good.

    To implement minimax, minimax_step_max() and minimax_step_min() are required
    (you can ignore alpha and beta).

    To implement minimax with alpha-beta pruning,
    minimax_step_max() and minimax_step_min() with alpha an beta are required.

    To implement expectimax, minimax_step_max() and minimax_step_expected_min() are required.

    You are free to implement/override any methods you need to.
    """

    def __init__(self, **kwargs: typing.Any) -> None:
        super().__init__(**kwargs)

    def _safe_get_legal_actions_for_successor(self, successor: pacai.core.gamestate.GameState) -> list[pacai.core.action.Action]:
        try:
            idx = successor.agent_index
        except Exception:
            return []

        if idx < 0:
            return []

        try:
            pos = successor.get_agent_position(idx)
            if pos is None:
                return successor.get_legal_actions(pos)
            return successor.get_legal_actions(pos)
        except Exception:
            return []

    def minimax_step_max(self,
            state: pacai.core.gamestate.GameState,
            ply_count: int,
            legal_actions: list[pacai.core.action.Action],
            alpha: float,
            beta: float,
            ) -> tuple[list[pacai.core.action.Action], float]:
        curr_best = -float("inf")
        best_actions: list[pacai.core.action.Action] = []

        for action in legal_actions:
            successor = state.generate_successor(action, self.rng)
            _, val = self.minimax_step(successor, ply_count, alpha, beta)

            if val > curr_best:
                curr_best = val
                best_actions = [action]
            elif val == curr_best:
                best_actions.append(action)

            alpha = max(alpha, curr_best)
            if self.alphabeta_prune and alpha >= beta:
                break

        return (best_actions, float(curr_best))

    def minimax_step_min(self,
            state: pacai.core.gamestate.GameState,
            ply_count: int,
            legal_actions: list[pacai.core.action.Action],
            alpha: float,
            beta: float,
            ) -> tuple[list[pacai.core.action.Action], float]:
        curr_best = float("inf")
        best_actions: list[pacai.core.action.Action] = []

        for action in legal_actions:
            successor = state.generate_successor(action, self.rng)
            _, val = self.minimax_step(successor, ply_count, alpha, beta)

            if val < curr_best:
                curr_best = val
                best_actions = [action]
            elif val == curr_best:
                best_actions.append(action)
            
            beta = min(beta, curr_best)
            if self.alphabeta_prune and alpha >= beta:
                break

        return (best_actions, float(curr_best))

    def minimax_step_expected_min(self,
            state: pacai.core.gamestate.GameState,
            ply_count: int,
            legal_actions: list[pacai.core.action.Action],
            alpha: float,
            beta: float,
            ) -> float:
        if len(legal_actions) == 0:
            return float(better_state_eval(state, self))
        
        total = 0.0
        
        for action in legal_actions:
            successor = state.generate_successor(action, self.rng)
            _, val = self.minimax_step(successor, ply_count, alpha, beta)
            total += val
        
        return total / len(legal_actions)

def better_state_eval(
        state: pacai.core.gamestate.GameState,
        agent: typing.Any | None = None,
        action: pacai.core.action.Action | None = None,
        **kwargs: typing.Any) -> float:

    """
    The better state eval considers
     ghost threats, food locations, capsules, and non-repeatitiveness.
    It goes through all the ghosts, calculates the Manhattan distance to each one.
    When the distance increases, the penalties get smaller and smaller.
    The pacman was originally dying quite fast
     so the penalties are massive as the distance is near.
    To counteract this, I check the distance in smaller magnitudes
      so that more careful decisions can be made.
    The more ghosts nearby, the greater the magnitude of penalties applied.
    The food locations are also considered as penalties
     get decreased for each remaining food piece left on the board.
    The pacman was also originally dying as it preferred food over survival
     so the reward for food is lower when ghosts are nearby so it prioritizes survival.
    Each capsule adds another penalty and distance to the capsule is also applied.
    Similarly, with the food, when collecting capsules, the reward is
     marginally better if there are ghosts nearby so it prefers survival
    The evaluation finally gets multiplied by 100 so that all these
     factors heavily influence the heuristic returned to the ageent.
    I used this as a reference when I was looking into state evaluation:
     https://github.com/khanhngg/CSC665-multi-agent-pacman/blob/master/multiagent/multiAgents.py.
    This gave me more insight on what weights matter where and how to better tackle this problem
     because my original tries didn't yield the minimum 75%.
    """
    pacman_pos = state.get_agent_position(0)
    if pacman_pos is None:
        return -10000000.0

    value = float(state.score) * 100.0

    min_dangerous_dist = float('inf')
    min_scared_dist = float('inf')
    try:
        agent_indexes = state.get_agent_indexes()
        dangerous_ghosts = []
        
        for agent_idx in agent_indexes:
            if agent_idx == 0:
                continue
            
            ghost_pos = state.get_agent_position(agent_idx)
            if ghost_pos is None:
                continue

            dist = abs(pacman_pos.row - ghost_pos.row) + abs(pacman_pos.col - ghost_pos.col)
            
            dangerous_ghosts.append((agent_idx, dist))
            if dist < min_dangerous_dist:
                min_dangerous_dist = dist
            
            if dist <= 1:
                value -= 100000.0
            elif dist <= 2:
                value -= 10000.0
            elif dist <= 3:
                value -= 2000.0
            elif dist <= 5:
                value -= 200.0 / (dist - 2.1)
            else:
                value -= 10.0 / (dist + 0.1)
        
        if len(dangerous_ghosts) >= 2:
            close_dangerous = [d for _, d in dangerous_ghosts if d <= 5]
            if len(close_dangerous) >= 2:
                value -= 1000.0 * len(close_dangerous)
    except Exception:
        pass

    try:
        food_grid = state.board.get_marker_positions(pacai.core.board.Marker('.'))
        food_list = list(food_grid)
        num_food = len(food_list)
        
        value -= num_food * 20.0
        
        if num_food > 0:
            min_food_dist = min(
                abs(pacman_pos.row - food.row) + abs(pacman_pos.col - food.col)
                for food in food_list
            )
            if min_dangerous_dist == float('inf') or min_dangerous_dist > 3:
                value -= min_food_dist * 2.0
            elif min_dangerous_dist > 5:
                value -= min_food_dist * 1.0
    except Exception:
        pass

    try:
        capsule_grid = state.board.get_marker_positions(pacai.core.board.Marker('o'))
        capsule_list = list(capsule_grid)
        
        if capsule_list:
            value -= len(capsule_list) * 30.0
            
            min_capsule_dist = min(
                abs(pacman_pos.row - cap.row) + abs(pacman_pos.col - cap.col)
                for cap in capsule_list
            )
            if min_scared_dist == float('inf') or min_scared_dist > 3:
                value -= min_capsule_dist * 3.0
            else:
                value -= min_capsule_dist * 1.5
    except Exception:
        pass

    try:
        legal = state.get_legal_actions(pacman_pos)
        value += float(len(legal)) * 2.0
    except Exception:
        pass

    return float(value)