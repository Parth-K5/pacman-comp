import pacai.core.agentinfo
import pacai.util.alias
import pacai.agents.dummy

def create_team() -> list[pacai.core.agentinfo.AgentInfo]:
    """
    Get the agent information that will be used to create a capture team.
    """

    return [
        pacai.core.agentinfo.AgentInfo(name = pacai.util.alias.AGENT_REFLEX.long),
        pacai.core.agentinfo.AgentInfo(name = pacai.util.alias.AGENT_REFLEX.long),
        pacai.core.agentinfo.AgentInfo(name = pacai.util.alias.AGENT_MINIMAX.long),
        pacai.core.agentinfo.AgentInfo(name = pacai.util.alias.AGENT_MINIMAX.long),
        pacai.core.agentinfo.AgentInfo(name = pacai.util.alias.AGENT_RANDOM.long),
    ]
