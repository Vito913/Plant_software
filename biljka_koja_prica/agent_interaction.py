from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, ChatMessage
from agent import PlantAgent
from agent_tools import ToolManager
from chroma_manager import ChromaManager
from emodel import EmotionalModel
import logging
import json
from agent_types import PadValues

class AgentEnvironment:
    def __init__(
        self,
        llm: ChatOpenAI,
        emotional_model: EmotionalModel,
        chroma_manager: ChromaManager,
        plant_type: str,
    ) -> None:
        self.llm = llm
        self.emotional_model = emotional_model
        self.chroma_manager = chroma_manager
        self.agent = None
        self.tools = []
        self.plant_type = plant_type
        self.memory = []
        self.logger = logging.getLogger(__name__)
        self.summarized_chat = None
        
    def initialize_agent(self) -> None:
        self.tools = ToolManager(
            chroma=self.chroma_manager, emotional_model=self.emotional_model
        ).get_tools()
        self.agent = PlantAgent(
            plant_type=self.plant_type,
            llm=self.llm,
            tools=self.tools,
            emotional_model=self.emotional_model,
            chroma_manager=self.chroma_manager,
        )
        
    
    def run_agent(self,input_text:str) -> None:
        self.logger.info("Running agent")
        message = HumanMessage(content=input_text)
        self.memory.append(message)
        if self.agent is None:
            self.logger.error("Agent not initialized. Please call initialize_agent() first.")
            raise
        
        response = self.agent.run(chat_history=self.memory)
        self.memory.append(response)
        self.memory= self._manage_chat_history(
            chat_history=self.memory,
            emodel=self.emotional_model,
            llm=self.llm,
            chroma_manager=self.chroma_manager)
        
        ## Talk back using speakers
        
    def _summarize_chat_history(self,chat_history: list[BaseMessage], llm: ChatOpenAI) -> str:
        """
        Summarize the chat history to a shorter form for memory.
        """
        chat_str = "\n".join(
            [f"{msg.__class__.__name__}: {msg.content}" for msg in chat_history]
        )
        prompt = f"""
        Reflect on the following chat history and summarize it in a few concise sentences. Use the first person to describe key events, emotions, and actions that occurred during the conversation, as if you're recounting your own participation. Focus on:
        1. Major events or turning points in the conversation.
        2. Notable emotions that were expressed in the exchange.
        3. Actions taken or decisions made by me (the model) during the conversation.
        Make sure to describe it as if you, the model, are narrating your involvement in the conversation.
        4. Maximum 4 sentences
        Chat History:
        {chat_str}

        Summary (in first-person): 
        """

        summary = llm.invoke([prompt])
        if isinstance(summary.content, str):
            return summary.content
        else:
            self.logger.error("Expected string but got %s", type(summary.content))
            raise ValueError(f"Expected string but got {type(summary.content)}")



    def _manage_chat_history(self,

        chat_history: list[BaseMessage],
        emodel: EmotionalModel,
        llm: ChatOpenAI,
        chroma_manager: ChromaManager,

        max_history: int = 15,
        keep_history: int = 3,
    ) -> list[BaseMessage]:
        """Manages chat history based on agent capabilities with type safety."""

        if len(chat_history) >= max_history:
            self.logger.info("Chat history length exceeded max_history. Trimming...")

            new_summary: str = self._summarize_chat_history(chat_history=chat_history, llm=llm)
            chroma_manager.add_interaction(
                emotion=emodel.get_highest_severity_pad(),
                text=new_summary,
            )
            # Keep the recent messages and add summary as first message
            recent_messages = chat_history[-keep_history:]
            summary_message = ChatMessage(role= "Memory",content=f"What happened recently: {new_summary}")
            chat_history = [summary_message] + recent_messages

        return chat_history

    def _serialize_pad_values(self, pad: PadValues) -> dict:
        """Serialize PadValues to a dictionary"""
        return {
            "pleasure": pad.pleasure,
            "arousal": pad.arousal,
            "dominance": pad.dominance
        }

    def get_current_emotional_state(self) -> dict:
        """Get the current emotional state in a serializable format"""
        current_pad = self.emotional_model.current_pad
        return self._serialize_pad_values(current_pad)
