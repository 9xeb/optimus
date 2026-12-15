import asyncio
import datetime
from dataclasses import dataclass, field, asdict
import json
import os
import time
from pathlib import Path

import httpx2
import numpy
import dspy
import mlflow

from mcp import ClientSession, ClientSessionGroup
from mcp.client.streamable_http import streamable_http_client
from mcp.client.session_group import StreamableHttpParameters, StdioServerParameters

from src.utils import require_approval, State, Metrics, Problem, Trajectory, Action, ToolCall, update_action_metrics, stream_dspy_program, Task, self_learn
from src.log import log_internal_event, log_error

from src.ctxseg import RCS
# from src.deact import DeAct

class Optimus():
    """
    Adds an interface to RCS module.
    Support env vars for connecting to OpenAI compatible APIs, Mlflow and a single MCP server.
    """
    def __init__(self, filepath: str = None, approval: bool = False, context_segmentation: bool = False):
        self.lm = dspy.LM(
            os.environ["OPENAI_API_MODEL"],
            api_base=os.environ["OPENAI_API_BASE"],
            api_key=os.environ["OPENAI_API_KEY"],
            model_type="chat",      # forces requesting streaming
            engine="litellm",       # forces engine capable of requesting streaming
            # reasoning_effort="none",                          # we let ReAct do the reasoning
            headers={"x-opencode-session": "optimus-agents"}, # necessary for OpenCode GO
            cache=False,     # stored in ~/.dspy_cache
        )
        # dspy.configure(lm=self.lm, callbacks=[LoggingCallback()])      # set default provider locally, can override with dspy.context
        # dspy.configure(lm=lm, adapter=dspy.ChatAdapter(use_native_function_calling=True))
        # dspy.configure(lm=lm, adapter=dspy.JSONAdapter(), track_usage=True)

        # Native function calling, if available provider-side, improves tool calling consistency
        dspy.configure(lm=self.lm, adapter=dspy.XMLAdapter(
            use_native_function_calling=True,
            parallel_tool_calls=True          # TODO: investigate how this works
        ), track_usage=True)
        # dspy.configure(lm=self.lm, adapter=dspy.ChatAdapter(
        #     use_native_function_calling=True,
        #     parallel_tool_calls=True          # TODO: investigate how this works
        # ), track_usage=True)
        # dspy.configure(
        #     lm=lm,
        #     adapter=dspy.JSONAdapter(use_native_function_calling=False), # easier for smaller models
        #     # adapter=dspy.ChatAdapter(
        #     #     use_native_function_calling=False,
        #     #     use_json_adapter_fallback=False,   # don't silently fall back to JSONAdapter
        #     # ),
        #     track_usage=True
        # )
        dspy.disable_litellm_logging()

        # Setup mlflow integration
        if os.environ.get("MLFLOW_API_BASE"):
            mlflow.set_tracking_uri(os.environ["MLFLOW_API_BASE"])
            mlflow.set_experiment("Optimus")
            mlflow.autolog()

        # Shared data between async Backend <-> Optimus <-> RCS
        self.state = State(
            lm=self.lm,
            filepath=filepath,        # RCS needs it to update memory file after clean execution
            tasks={},                 # RCS full state
            qna={},                   # RCS long term memory, a.k.a examples
            start=None,               # The start time of the current session
            root=None,                # RCS root task pin, used to build working memory
            parent=None,              # RCS parent task cursor, Frontend uses to graphically link situations to task
            current=None,             # RCS current task cursor
            # discovered_tools=[],      # RCS tracks discovered tools, clears with new task
            # approval=approval,        # Instructs RCS to for approvals or not
            goal=None,       # RCS enriches tool calls with motive, user approves via Backend
            situation=None,             # RCS generates situations for user
            resolution=None,          # Situation feedback from user via Backend
            situation_event=asyncio.Event(),  # RCS and Backend signal each other when user provides feedback to get agent unstuck
            control_event=asyncio.Event(),    # RCS and Backend signal each other when user orders to pause/resume/checkpoint execution
            tokens=asyncio.Queue(),   # Main stream of all tokens out of RCS
            actions=asyncio.Queue(),  # High level actions being performed by RCS
            trajectory=[],            # The current execution trajectory, as a list of action strings
            job=None,                 # Backend ensures consistency against incoming requests
            error=None,               # Frontend displays this in case of problems
            metrics=Metrics(sizes=[], reuses=[]),        # RCS metrics (such as actions per minute)
            # sim=[],                    # Experimental self-evolving memory of problems and actions taken to solve them
            paused=False,              # Pause button
            memory=[],                  # global memory set, masks applicable
            historical_memory=[],
            # session=[]
        )
        # Load memories from file
        if self.state.filepath and Path(self.state.filepath).exists():
            log_internal_event(f"[Optimus] Retrieving memories from file: {self.state.filepath}")
            with open(self.state.filepath, 'r', encoding='utf-8') as f:
                contents = json.loads(f.read())
                # memories_count = 0
                for item in contents["tasks"]:
                    # Build tasks first
                    self.state.tasks = self.state.tasks | {
                        item["title"]: Task(
                            title=item["title"],
                            task=item["title"],
                            kind=item["kind"],
                            imports=[],
                            # memory=item["memory"]
                        )
                    }
                    # if item["kind"] == "root":
                    #     memories_count += len(item["memory"])
                for item in contents["tasks"]:
                    # Then build imports
                    self.state.tasks[item["title"]].imports = [
                        self.state.tasks[imported_task]
                        for imported_task in item["imports"]
                    ]
                self.state.memory = contents["memory"]
                # memories = json.loads(f.read())
                # self.state.tasks = memories.get("tasks")
                # self.state.qna = memories.get("qna")
                log_internal_event(f"[Optimus] Known Tasks: {[task.title for title, task in self.state.tasks.items()]}")
                log_internal_event(f"[Optimus] There are {len(self.state.memory)} unique memories, across {len(self.state.tasks.keys())} tasks.")
                # log_internal_event(f"[Optimus] Known Examples: {json.dumps(self.state.qna, indent=4)}")

        self.approval = approval
        self.context_segmentation = context_segmentation

    async def reap(self, task: str):
        """
        Grow the memories while solving the tasks in the meantime
        This is the section that retrieves and wraps MCP tools around approval gates
        """
        try:
            # # # # async with httpx2.AsyncClient(
            # # # #     headers={
            # # # #         "Authorization": f"Bearer {os.environ["MCP_TOKEN"]}"
            # # # #     } if os.environ.get("MCP_TOKEN") else None,
            # # # #     follow_redirects=True,
            # # # # ) as http_client:
            # # # #     async with streamable_http_client(os.environ["MCP_GATEWAY"], http_client=http_client) as (read, write):
            # # # #         async with ClientSession(read, write) as session:
            # # # #             await session.initialize()
            # # # #             tools = await session.list_tools()


                    # TODO: build this servers to point to all available tools in the gateway, for example:
                    # servers = {
                    #     "github": {
                    #         "type": "http",
                    #         "url": "https://github-mcp.example.com/mcp",
                    #         "api_key": "github-token",
                    #     },
                    #     "filesystem": {
                    #         "type": "stdio",
                    #         "command": "npx",
                    #         "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
                    #     },
                    #     "database": {
                    #         "type": "http",
                    #         "url": "https://database-mcp.example.com/mcp",
                    #         "api_key": "database-token",
                    #     },
                    # }
                    servers = {
                        "gateway": {
                            # "url": "http://127.0.0.1:9090/browser",
                            "url": os.environ["MCP_GATEWAY"],
                            "api_key": os.environ["MCP_TOKEN"]
                        }
                    }
                    async with ClientSessionGroup() as group:
                        for name,server in servers.items():
                            if server.get("url"):
                                params = StreamableHttpParameters(
                                    url=server["url"],
                                    headers={"Authorization": f"Bearer {server["api_key"]}"},
                                )
                            else:
                                params = StdioServerParameters(
                                    command=server["command"],
                                    args=server.get("args", []),
                                    env=server.get("env"),
                                )
                            await group.connect_to_server(params)
                        # All tools from both servers
                        tools = group.tools
                        log_internal_event(f"Got these tools: {group.tools}")
                        # tools = await group.list_tools()

                        mcp_tools = [
                            # dspy.Tool.from_mcp_tool(session, tool)
                            dspy.Tool.from_mcp_tool(group, tool)
                            # # # # for tool in tools.tools
                            for name,tool in tools.items()
                            if tool.name != "sandbox_execute_code" # hide problematic tool
                            # if tool.name == "sandbox_execute_bash" # hide problematic tool
                        ]

                        gated_mcp_tools = [
                            dspy.Tool(
                                require_approval(self.state, tool.func, tool.name),
                                name=tool.name,
                                desc=tool.desc,
                                args=tool.args,
                                arg_types=tool.arg_types
                            )
                            for tool in mcp_tools
                        ]

                        # Tools have .name, .desc that can be used for discovery
                        log_internal_event(f"MCP TOOLS: {[tool.name for tool in mcp_tools]}")

                        # Refine the task with all known examples
                        # self.grow(task=task, new_examples=[])
                        # This is the entrypoint of the repeated context segmentation
                        agent = RCS(
                            state=self.state,
                            # # # # tools=dynamic_tools,
                            tools=mcp_tools,
                            info={},
                            context_segmentation=self.context_segmentation
                        )

                        # Starts the async RCS task
                        agent_task = await agent.acall(task=task)
                        # self-learn from mistakes
                        # self.grow(task=self.state.parent)
        except* Exception as eg:
            if isinstance(eg, BaseExceptionGroup):
                for e in eg.exceptions:
                    # logger.exception("real error", exc_info=e)
                    self.state.error = "Probable MCP connection problem."
                    log_error(f"Optimus critical error: {e} ({self.state.error})")
            else:
                log_error(f"Optimus critical error: {eg}")
            # signal failing tasks
            for title,task in self.state.tasks.items():
                if task["state"] == "awake":
                    task["state"] = "failing"
            raise e

    # def grow(self, task: str, new_examples: list):
    # async def grow(self, task: Task, new_examples: list = None):
    async def grow(self, new_examples: list = None):
        """Refine the given task's instructions using the available examples"""
        if new_examples is None:
            new_examples = []
        new_dataset_entries = [
            {
                "task": self.state.current.title,
                "source": "directive",
                "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
                "input": self.state.current.task,
                "output": item
            }
            for item in new_examples
        ]
        self.state.memory += new_dataset_entries
        # self.state.tasks[self.state.current.title].memory += new_dataset_entries
        # self.state.tasks[self.state.current.title]["dataset"] += new_dataset_entries
        # self.state.tasks[self.state.parent.title]["dataset"] += new_dataset_entries
        log_internal_event(f"[Optimus] Grown dataset for running tasks: [{self.state.current.title}]")
        # log_internal_event(f"[Optimus] Updated dataset for running tasks: [{self.state.current.title}, {self.state.parent.title}]")

    def prune(self, task: str):
        """Remove a root task"""
        if task not in list(self.state.tasks.keys()):
            log_internal_event(f"[OPTIMUS] Unable to delete non-existing task [{task}]")
            return f"Task [{task}] does not exist."
        else:
            # Remove all references to task as a dependency
            for _,v in self.state.tasks.items():
                v.imports = [dep for dep in v.imports if dep.title != task]
            # Remove task
            del self.state.tasks[task]
            log_internal_event(f"[OPTIMUS] Removed all references to [{task}]")
            return

    def graft(self, task: str, deps: list[str]):
        """Reconnect task with new dependencies"""
        if task not in list(self.state.tasks.keys()):
            return f"Task [{task}] does not exist."
        # elif any(dep not in list(self.state.tasks.keys()) for dep in deps):
        #     return f"At least one dependency in {deps} does not exist."
        else:
            log_internal_event(f"[OPTIMUS] Grafting [{task}] with new dependencies: {deps}")
            for dep in deps:
                if self.state.tasks.get(dep):
                    # log_internal_event(f"Task [{dep}] becomes child of [{task}].")
                    # self.state.tasks[task].children.append(self.state.tasks[dep])
                    if self.state.tasks[dep].kind == "root":
                        log_internal_event(f"[{task}] now imports [{dep}].")
                        self.state.tasks[task].imports.append(self.state.tasks[dep])
                    else:
                        log_internal_event(f"[{task}] cannot import from [{dep}] because the latter is not a root task.")
                else:
                    log_internal_event(f"[{task}] cannot import from [{dep}] because the latter does not exist.")

            # self.state.tasks[task]["dependencies"] = deps

            # # # Add tip (will be consumed at the next run of the task)
            # # if tip is not None:
            # #     self.state.tasks[task]["dataset"] += [tip]
            # #     self.state.tasks[task]["tier"] = 0
            return

    def plant(self, task: str, deps: list[str]):
        """Create a new task, or update its dependencies"""
        # Ensure sane defaults for task
        if not self.state.tasks.get(task):
            self.state.tasks[task] = Task(
                title=task,
                task=task,
                kind="root",
                # ttl=60,
            )
            # self.state.tasks[task] = {
            #     "old_task": task,   # this is the previous iteration of the task, used to highlight differences with current task in UI
            #     "task": task,
            #     "kind": "root",
            #     "state": "sleeping",
            #     "tier": 1,  # starts at tier one to avoid refining nothing
            #     "ttl": 60,  # 60 minutes by default
            #     "dataset": [],     # consumed when refining task before start
            #     # "tips": [],         # consumed during task execution
            #     "qna": [],
            #     "trajectory": []
            # }
            self.graft(task, deps)
            return
        else:
            return f"Task [{task}] already exists"

    async def stop(self):
        """Stop a running job"""
        if not self.state.job.done():
            self.state.job.cancel()
            log_internal_event(f"[OPTIMUS] Trying to cancel job.")
            # Let it observe CancelledError and run its own cleanup
            await asyncio.gather(self.state.job, return_exceptions=True)
            self.state.job = None
            self.state.situation = None
            self.state.tokens = asyncio.Queue()
            self.state.parent = None
            self.state.current = None
            for title,task in self.state.tasks.items():
                if task.status == "awake":
                    task.status = "sleeping"
            log_internal_event("[OPTIMUS] Job cancelled.")

    # # async def self_improve(self, call: ToolCall, outcome: dict):
    # async def self_improve(self):
    #     """
    #     Update experimental self-improving memory.
    #     Record any discrepancy between predicted and observed outcomes
        
    #     Args:
    #         calls: list of tool calls
    #         outcome: environment's response to last call (can be user's refusal)
    #     """
    #     # Simpler version: update self.state.parent.task given trajectory
    #     log_internal_event(f"[SIM] Attempting to improve task")
    #     improve = dspy.ChainOfThought(
    #         dspy.Signature(
    #             "agent_prompt, past_trajectory -> improved_agent_prompt: str | None",
    #             instructions="Improve the agent prompt given mistakes made in its past trajectory, if any."
    #         )
    #     )
    #     improvement = improve(
    #         agent_prompt=self.state.parent.task,
    #         past_trajectory=[asdict(call) for call in self.state.trajectory]
    #     )
    #     log_internal_event(f"[SIM] {str(improvement.reasoning)}")
    #     if (
    #         improvement.improved_agent_prompt is not None and
    #         improvement.improved_agent_prompt.lower() not in ["none", "null"]
    #     ):
    #         self.state.parent.task = improvement.improved_agent_prompt
    #         log_internal_event(f"[SIM] Updated root task to: [{improvement.improved_agent_prompt}]")
    #     else:
    #         log_internal_event(f"[SIM] Nothing to improve in the parent task")
    #     return

        # # # # # Compare prediction with reality and find discrepancies, if any
        # # # # await self.state.tokens.put({"task": self.state.current.title, "data": "Updating self-improving memory..."})
        # # # # reflect = dspy.ChainOfThought(
        # # # #     signature="intent, outcome -> discrepancy: None"
        # # # # )
        # # # # reflection = reflect(
        # # # #     intent=call.goal,
        # # # #     outcome=outcome
        # # # # )
        # # # # await self.state.tokens.put({"task": self.state.current.title, "data": f"{str(reflection.reasoning)}"})
        # # # # log_internal_event(f"[SIM] {str(reflection.reasoning)}")
        # # # # if reflection.discrepancy is not None and reflection.discrepancy.lower() not in ["none", "null"]:
        # # # #     log_internal_event(f"[SIM] Recording unexpected trajectory outcome: {reflection.discrepancy}")
        # # # #     trajectory = Trajectory(
        # # # #         # calls=self.state.trajectory+[call],
        # # # #         actions=self.state.trajectory+[Action(name=call.name, args=call.args)],
        # # # #         predicted_outcome=call.goal,
        # # # #         observed_outcome=reflection.discrepancy
        # # # #     )
        # # # #     matching_problem = None
        # # # #     # Cite a matching problem by root cause
        # # # #     for problem in self.state.sim:
        # # # #         if call.root_problem == problem.root_problem:
        # # # #             log_internal_event(f"[SIM] Citing root problem: {call.root_problem}")
        # # # #             matching_problem = problem
        # # # #     # Or name a new problem deterministically
        # # # #     if matching_problem is None:
        # # # #         log_internal_event(f"[SIM] Naming new root problem: {call.root_problem}")
        # # # #         matching_problem = Problem(root_problem=call.root_problem, attempts=[trajectory])
        # # # #         self.state.sim += [matching_problem]
        # # # #     # Append attempt with discrepancy to its matching problem
        # # # #     log_error(f"[SIM] Appending trajectory: {trajectory}")
        # # # #     matching_problem.attempts += [trajectory]
        # # # # else:
        # # # #     # Actions where predicted outcome matches observed outcome do not update SIM
        # # # #     log_internal_event(f"[SIM] Trajectory's outcome matches expectations, nothing to learn.")

