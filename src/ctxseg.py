import asyncio
import datetime
from dataclasses import asdict
from enum import Enum
import json
from pathlib import Path
import time

import numpy
import dspy
# from dspy.utils.usage_tracker import track_usage

from src.log import log_internal_event, log_error
from src.utils import stream_dspy_program, State, Task, update_action_metrics, self_learn
from src.react import OAgent

class RCS(dspy.Module):
    """
    Context Segmentation in DSPy. Based on the paper submitted at RAISE 2026, with a few twists:
        1. give_up tool is replaced with self.user;
        2. run_strategy tool is replaced with self.agents, enabling more sophisticated architectures to spawn;
        3. async design, to integrate RCS into real world systems.

    As RCS works the problem, it updates a shared internal state and evolves agent architecture.
    """

    # class ObserveTools(dict):
    #     """
    #     Class to mutate how dspy.ReAct handles wrong tool names.
    #     By default, dspy.ReAct crashes the agent.
    #     This lets weaker LLMs observe their mistakes.
    #     """
    #     def __missing__(self, name):
    #         log_internal_event(f"[RCS] LLM did not wrap tool: {name}. Letting it observe the mistake.")
    #         raise KeyError(
    #             f"You must wrap `{name}` with `run_tools`."
    #         )

    def __init__(self, state: State, tools: list[dspy.Tool] = None, info: list = None, context_segmentation: bool = False):
        super().__init__()

        self.context_segmentation = context_segmentation
        self.info = info if info else {}    # additional info to always pass to agents
        self.external_tools = tools if tools else []
        self.external_tools_dict = {
            tool.name: tool
            for tool in tools
        }
        self.state = state
        self.events = {}            # dictionary of events
        # self.transferable_lessons = []

        log_internal_event(f"[RCS] Building standard signature")
        # self.standard_signature = "info: list, task: dict -> answer"
        # self.standard_signature = dspy.Signature(
        #     "info: list, task -> answer, tips: list = []",
        #     instructions="""
        #     Perform the task given the available info.
        #     Provide two outputs: an answer, and some tips to minimize mistakes, if any, in future trajectories.
        #     """
        # )
        # log_internal_event(f"[RCS] Building explorer module")
        # self.explore = dspy.ReAct(
        #     signature=self.standard_signature,
        #     tools=[dspy.Tool(self.agents), dspy.Tool(self.user)]
        # )

        # TODO: decision model loop
        # self.agents = DeAct(
        #     # Signature is implicitly the task
        #     tools=self.external_tools
        # )

        # self.state.parent = None     # Task focus, used to connect dependencies
        self.awakened_list = []
        self.previous_plan_size = 0

    # def forward(self, task, **kwargs):
    #     """
    #     Expand on explorer-worker segmentation with knowledge_base
    #     """
    #     exploration = self.agents(
    #         tasks=[Task(title=task, task=task, kind="root", dependencies=[], ttl=60)]
    #     )
    #     log_internal_event(f"Sync NOT Stored answer to: {json.dumps([task], indent=4, default=str)} in dataset.")
    #     return dspy.Prediction(report=exploration[0]["report"])

    async def aforward(self, task, **kwargs):
        """
        Run RCS program asynchronously.

        1. Re-Route to existing task if present.
        2. Grow new root task otherwise.
        3. When the root task is done, waits for user review in self.state
        4. If review is not empty, grow a new root task dependent on the previous root task
        """
        self.previous_plan_size = 0
        self.state.error = None
        self.state.root = None
        self.state.parent = None
        self.state.current = None
        self.awakened_list = []
        try:
            # Remove non-root tasks
            log_internal_event("[RCS] Removing all non-root tasks.")
            self.state.tasks = {
                key: value
                for key,value in self.state.tasks.items()
                if self.state.tasks[key].kind == "root"
            }

            while task:
                log_internal_event(f"[RCS] Starting recursive agent for [{task}]")

                # TODO: implement retry vs follow-up (this semi-automates topology updates)
                # There is always at least one plan (the root plan)
                exploration = await self.plan(
                    steps=[task],
                    parallel=False,
                    pivot=self.state.root is not None and self.state.root.title != task
                    # splittable=True
                )
                await self.state.tokens.put(None)  # signal end of CtxSeg loop
                await self.state.actions.put(None) # signal end of CtxSeg loop
                self.state.parent = None   # reset focus

                # Review situation here
                self.state.situation = {
                    "type": "review",
                    "task": task,
                    # "output": exploration[0]["report"]
                }
                log_internal_event(f"[SITUATION] {self.state.situation}")
                await self.state.situation_event.wait()
                self.state.situation_event.clear()  # signal backend
                self.state.situation = None
                # Three possible resolutions: stop, retry and follow-up (pivot)
                if self.state.resolution:
                    order = self.state.resolution["order"]
                    message = self.state.resolution["message"]
                    if order == "pivot":
                        log_internal_event(f"[RCS] Pivoting from [{self.state.root.title}] to [{message}]")
                        # To pivot, change task and reset working memory (except root reports)
                        task = message
                        # Keep any root task report visible, for chaining
                        self.awakened_list = [
                            item
                            for item in self.awakened_list
                            if self.state.tasks[item].kind == "root"
                        ]
                    elif order == "retry":
                        log_internal_event(f"[RCS] Retrying [{self.state.root.title}] with new tip: [{message}]")
                        # To retry, first add memory from user, then reset working memory and keep task as is
                        self.state.memory.append({
                            "source": "user",
                            "task": task,
                            "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
                            "input": task,
                            "output": message
                        })
                        self.awakened_list = []
                        self.state.root = None,
                        self.state.parent = None,
                        self.state.current = None
                        self.state.error = None
                        # and try again with new memory from user
                    elif order == "stop":
                        log_internal_event(f"[RCS] Stopping at [{self.state.root.title}]")
                        task = None

            # Update historical memory set and clean up non-root tasks
            for awakened in self.awakened_list:
                log_internal_event(f"Putting task [{awakened}] to sleep.")
                self.state.tasks[awakened].status = "asleep"
                # log_internal_event(f"Pooling historical memories from [{awakened}].")
                # # For asking and answering questions about past observations
                # self.state.historical_memory += [
                #     item
                #     for item in self.state.tasks[awakened].memory
                #     if item not in self.state.historical_memory
                # ]
                log_internal_event(f"Cleaning up task [{awakened}].")
                if self.state.tasks[awakened].kind != "root":
                    del self.state.tasks[awakened]


            # Finally, save memories to file
            if self.state.filepath:
                with open(self.state.filepath, 'w', encoding='utf-8') as f:
                    # f.write(json.dumps({"tasks": self.state.tasks, "qna": self.state.qna}, indent=4))
                    f.write(
                        json.dumps(
                            {
                                "tasks": [
                                    {
                                        "title": task.title,
                                        "task": task.task,
                                        "kind": task.kind,
                                        "imports": [imported.title for imported in task.imports],
                                        # "memory": task.memory
                                    }
                                    for title, task in self.state.tasks.items()
                                ],
                                "memory": self.state.memory
                            }, indent=4))
            log_internal_event(f"[RCS] Saved tasks to file {self.state.filepath}")

            self.state.root = None
            self.state.parent = None
            self.state.current = None

            # And return last report to caller
            return dspy.Prediction(report=exploration[0]["report"])
        except Exception as e:
            log_error(f"[RCS] Critical aforward error: {e}")
            self.state.error = f"RCS aforward is failing, this is most likely a bug: {e}"
            # all awake tasks to sleep
            for title in self.state.tasks.keys():
                if self.state.tasks[title].status == "awake":
                    log_error(f"[RCS] Forcefully putting task [{title}] to sleep due to critical error")
                    self.state.tasks[title].status = "failing"
            raise e
            # return dspy.Prediction(report="Agents crashed")

    async def step(self, step: str):
        """
        Submit a low-level step to solve what you think are the most impending point of the main task.
        If a step returns unsatisfactory results, think outsidet the box and attempt novel approaches. 
        """
        return await self.plan(steps=[step], parallel=False)

    # async def plan(self, title: str, task: str, kind: str, ttl: str):
    # TODO: implement parallel flag. Parallel tasks are run, for non-parallel tasks only the first is run
    # async def plan(self, steps: list[Task], parallel: bool):
    # async def plan(self, sequential_steps: list[str] = None, parallel_steps: list[str] = None):
    # async def plan(self, steps: list[str], parallel: bool, splittable: bool) -> list:
    async def plan(self, steps: list[str], parallel: bool = False, pivot: bool = False) -> list:
        """
        Submit a plan as a list of low-level steps to solve what you think are the most impending points of the main task.
        The plan will be carried out and a report for each step will be returned.

        Steps in a plan can fail if the wording you provided is too complex or the underlying agent made some mistakes.
        In that case, think outside the box and attempt novel approaches through this same interface.

        Declare if all the steps can run in parallel via the `parallel` flag.
        """
        # Declare if the steps can be further split into lower-level steps, using the `splittable` flag.
        # If the steps in the plan can be executed in parallel, you must declare it by setting the `parallel` flag to True.
        # Example call:
        #     next_tool_args = {"steps": [{"title": "...", "task": "...", "kind": "...", "ttl": ...}, {"title": ...}, {"title": ...}]}
        # Args:
        #     title: title of the part.
        #     task: instructions to perform the part.
        #     kind: kind of task.
        #     ttl: how long the output of this task should be valid, in minutes.
        # When previous subtasks yield new information, leverage this information when submitting the next subtask.
        # Example call:
        #     next_tool_args = {"subtask": {"title": "...", "task": "...", "kind": "..."}}
        # subtask = Task(
        #     title=title,
        #     task=task,
        #     kind="leaf" if kind != "root" else kind,
        #     ttl=ttl
        # )

        # if splittable and self.previous_plan_size == len(steps):
        #     # If LLM split N tasks into N tasks, we disable splitting deterministically
        #     log_internal_event(f"[PLAN] LLM just tried to split a plan of {self.previous_plan_size} tasks into {len(steps)} tasks. Forcefully disable splitting this branch.")
        #     # return await self.plan(steps=steps, parallel=parallel, splittable=False)
        #     return await self.plan(steps=steps, splittable=False)
        # self.previous_plan_size = len(steps)

        if len(steps) == 0:
            return ["Cannot execute empty plan."]

        # Reformat agent-friendly `steps` into program-friendly `subtasks`
        subtasks = []
        for step in steps:
            if step not in list(self.state.tasks.keys()):
                if self.state.root is None:
                    kind="root"
                else:
                    # kind="branch" if splittable else "leaf"
                    kind="leaf" if not pivot else "root"
                # log_internal_event(f"[PLAN] Creating new subtask [{step}] (kind: {kind}) (root: {self.state.root})")
                # Create new subtask
                subtask = Task(
                    timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
                    title=step,
                    task=step,
                    kind=kind,
                    # imports=[]
                    # This treats a special case for direct follow ups by the user from the chat
                    imports=[self.state.root.title] if (self.state.root.title is not None and kind == "root") else []
                )
                self.state.tasks = self.state.tasks | {step: subtask}
                subtasks.append(subtask)
            else:
                log_internal_event(f"[PLAN] Reusing existing subtask [{step}]")
                # Reuse existing subtask
                # self.state.tasks[step].parents.append(self.state.current)
                subtasks.append(self.state.tasks[step])

        if self.state.root is None:
            self.state.root = subtasks[0]

        self.state.error = None # clear errors
        outputs = []
        ghost_outputs = []

        # # Plan control: explore vs exploit
        # if not parallel and len(subtasks) > 1:
        #     # Trick the LLM into providing small steps, run them all if parallel, else run only the first one and prompt to review the rest
        #     # If plan is not explicitly parallel, only run the first task to mitigate speculating too far away
        #     # This increases chance that the first step is a small step when in discovery, and also capitalizes on situations where parallelizing is good (e.g. RCA ten k8s namespaces after discovery without losing track of them)
        #     subtasks = [subtasks[0]]
        #     ghost_outputs += [
        #         {"title": step.title} | {
        #             "report": f"Skipped to allow revising the next plan in light of new information from: [{subtasks[0].title}]."
        #             }
        #         for subtask in subtasks[1:]
        #     ]

        for subtask in subtasks:
            update_action_metrics(state=self.state, action_count=1)
            log_internal_event(f"[AGENTS] Spawned with task: {subtask}")
            try:
                # # After sanity checks, register current tasks as dependencies of parent task
                # if self.state.parent is not None:
                #     if subtask.title not in [child.title for child in self.state.parent.children]:
                #         log_internal_event(f"[PLAN] Subtask [{subtask.title}] is now a child of [{self.state.parent.title}]")
                #         self.state.parent.children.append(subtask)
                #     else:
                #             log_internal_event(f"[PLAN] Subtask [{subtask.title}] is already a child of [{self.state.parent.title}]")

                # # if subtask.kind != "root" and self.state.parent is not None:
                # if subtask.kind != "root":
                #     if subtask.title not in [child.title for child in self.state.tasks[self.state.parent.title].children]:
                #         # log_internal_event(f"[{subtask.title}] registered as dependency of [{self.state.parent.title}]")
                #         if subtask.title not in [child.title for child in self.state.tasks[self.state.parent.title].children]:
                #             log_internal_event(f"[PLAN] Subtask [{subtask.title}] is now a child of [{self.state.parent.title}]")
                #             self.state.tasks[self.state.parent.title].children.append(subtask)
                #         else:
                #             log_internal_event(f"[PLAN] Subtask [{subtask.title}] is already a child of [{self.state.parent.title}]")

                # # This rebuilds context and runs each task
                # # Ensure sane defaults for new task
                # if not self.state.tasks.get(subtask.title):
                #     self.state.tasks[subtask.title] = {
                #         "dependencies": [],
                #         # "tips": [],
                #         # "dataset": [],
                #         "dataset": [],
                #         "trajectory": []
                #     }
                # self.state.tasks[subtask.title]["trajectory"] = []     # reset trajectory in any case

                # 0. Attempt a cache hit on previously reported root task dependencies
                # if subtask.kind == "root" and subtask.title != self.state.parent.title and not self.is_task_expired(subtask.title):
                # if subtask.title in self.awakened_list:
                #     log_internal_event(f"[{subtask.title}] already awakened for this session.")
                #     continue
                #     # # Update working memory index
                #     # self.awakened_list += [subtask.title]
                # else:

                # If task was not run in the current session, refresh it
                if subtask.title not in self.awakened_list:
                    # if subtask.kind != "leaf":
                    # for child in self.state.tasks[subtask.title].children:
                    #     log_internal_event(f"[AGENT] Ensuring child [{child.title}] of [{subtask.title}] is renewed.")
                    #     await self.plan(
                    #         steps=[child.title],
                    #         parallel=False,
                    #         splittable=(child.kind != "leaf")
                    #     )

                    for imported_task in self.state.tasks[subtask.title].imports:
                        log_internal_event(f"[AGENT] Importing [{imported_task.title}] to [{subtask.title}].")
                        await self.plan(
                            steps=[imported_task.title],
                            parallel=False,
                            # splittable=(imported_task.kind != "leaf")
                        )

                    # 2. Route to module according to task's kind and context segmentation policy
                    if (subtask.kind.lower() in ["leaf"]) or not self.context_segmentation:
                        # log_error(f"[AGENT] Picking leaf agent")
                        module = OAgent(
                            state=self.state,
                            tools=self.external_tools,
                            discovery=True,
                            # working_memory=self.build_procedural_memory() + self.build_episodic_memory(subtask)
                        )
                    else:
                        # agent capable of spawning other agents
                        # log_error(f"[AGENT] Picking branch agent")
                        module = OAgent(
                            state=self.state,
                            # tools=[dspy.Tool(func=self.plan)],
                            tools=[dspy.Tool(func=self.step)],
                            discovery=False,
                            escalation=True
                            # working_memory=self.build_procedural_memory() + self.build_episodic_memory(subtask)
                        )
                        await self.state.actions.put({"task": subtask.title, "data": "Breaking down the task..."})
                    log_internal_event(f"List of awakened tasks for this session: {self.awakened_list}")

                    # 3. Build up info for RAG (includes working memory)
                    # info = self.build_tips(task) + self.build_episodic_memory(task)
                    # # # # info = self.build_episodic_memory(subtask)

                    # 4. Run task
                    log_internal_event(f"[RCS] Running task")
                    try:
                        # Wake up task
                        self.state.tasks[subtask.title].status = "awake"
                        # self.state.tasks[subtask.title] = self.state.tasks[subtask.title] | {
                        #     "kind": subtask.kind,
                        #     "old_task": subtask.task,
                        #     "task": subtask.task,
                        #     "ttl": subtask.ttl,
                        #     "state": "awake",
                        #     "trajectory": []    # reset trajectory
                        # }


                        # # Cursor management - going down
                        # parent = self.state.parent
                        # if subtask.kind != "leaf":
                        #     # Restore focus to parent root task
                        #     log_internal_event(f"[RCS] Parent going from [{self.state.parent}] to [{self.state.current}]")
                        #     self.state.parent = self.state.current
                        #     # self.state.parent = previous   # restore previous focus
                        # log_internal_event(f"[RCS] Current going from [{self.state.current}] to [{subtask}]")
                        # self.state.current = subtask

                        # # if subtask.kind in ["complex", "root"]:
                        # if subtask.kind != "leaf":
                        #     # If task is not simple, sub-tasks can spawn, so we switch parent
                        #     previous = self.state.parent
                        #     self.state.parent = subtask       # switch parent

                        # await self.state.actions.put({"task": subtask.title, "data": "Getting some context..."})
                        # Move cursor to subtask
                        self.state.current = subtask
                        # Reset memory for subtask
                        self.state.current.memory = self.state.memory
                        # Refresh timestamp for subtask
                        self.state.current.timestamp = datetime.datetime.now(datetime.UTC).isoformat()
                        # Start the actual ReAct loop
                        execution = await self.recurse(
                            module=module,
                            task=subtask,
                            # info=info
                        )

                        # # Cursor management - going up
                        # log_internal_event(f"[RCS] Current going from [{self.state.current}] to [{self.state.parent}]")
                        # self.state.current = self.state.parent
                        # log_internal_event(f"[RCS] Parent going from [{self.state.parent}] to [{parent}]")
                        # self.state.parent = parent

                        # 5. Update task state and put task to sleep
                        log_internal_event(f"Putting [{subtask.title}] back to sleep.")
                        self.state.tasks[subtask.title].status = "sleeping"
                        self.state.tasks[subtask.title].output = execution.report
                        # self.state.tasks[subtask.title].timestamp = datetime.datetime.now(datetime.UTC).isoformat()
                        # Update working memory index
                        self.awakened_list += [subtask.title]

                        # # self.state.discovered_tools = []    # clear list of discovered tools
                        # self.state.tasks[subtask.title] = self.state.tasks[subtask.title] | {
                        #     "state": "sleeping",
                        #     "report": execution.report,
                        #     "timestamp": datetime.datetime.now(datetime.UTC).isoformat()
                        # }
                        # if self.is_task_expired(subtask.title):
                        #     # Update timestamp if cache expired
                        #     self.state.tasks[subtask.title]["timestamp"] = datetime.datetime.now(datetime.UTC).isoformat()


                        # outputs += [
                        #     {"title": subtask.title} | self.state.tasks[subtask.title]
                        # ]
                        outputs += [
                            {
                                "step": subtask.title,
                                "report": self.state.tasks[subtask.title].output,
                            }
                        ]
                    except (dspy.LMError, dspy.AdapterParseError) as e:
                        log_error(f"[AGENTS] [{subtask}] ERROR: {e}")
                        self.state.tasks[subtask.title].status = "failing"
                        # self.state.tasks[subtask.title] = self.state.tasks[subtask.title] | {"state": "failing"}
                else:
                    log_internal_event(f"[PLAN] Subtask [{subtask.title}] was already awakened in the current session.")
            except Exception as e:
                log_error(f"[AGENTS] Critical error: {e}")
                self.state.error = f"Agents are failing, this is most likely a bug: {e}"
                raise e

        log_internal_event(f"Returning task: {outputs}")
        return outputs + ghost_outputs

    async def recurse(self, module: dspy.Module, task: Task, retries: int = 3):
        """
        Run a dspy.module against a task with RAG info

        Return:
            a report on the task
        """
        prediction = dspy.Prediction(report="Agent was unable to complete the task.", working_memory=[], memory=[])
        with dspy.utils.usage_tracker.track_usage() as usage_tracker:
            try:

                # # parent = self.state.parent
                # self.state.current = task
                log_payload = {"task": task}
                log_internal_event(f"[RECURSE] {json.dumps(log_payload, indent=4, default=str)}")

                # # log_error(f"[RECURSE] (parent: [{self.state.parent.title if self.state.parent is not None else None}]) (current: [{self.state.current.title}])")

                # # Reset memory for task
                # # self.state.current.memory = self.build_procedural_memory() + self.build_episodic_memory(task)
                # self.state.current.memory = self.state.memory
                
                # # Begin `steering` situation
                # self.state.situation = {
                #     "type": "steering",
                #     "root": self.state.root.title,
                #     "task": self.state.current.title,
                #     "memory": self.state.current.memory,
                # }

                # Stream tokens to specified asyncio queue
                prediction = await stream_dspy_program(
                    state=self.state,
                    queues=[self.state.tokens],
                    module=module,
                    task=task,
                    # episodic_memory=self.build_episodic_memory(task)
                    working_memory=self.state.current.memory
                    # working_memory=self.state.memory
                )
                self.state.memory.append({
                    "task": task.title,
                    "source": "agent",
                    "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
                    "input": task.task,
                    "output": prediction.report,
                    # "user_review": TO BE ADDED HERE AFTER ADDITION (memories become immutable for the first time here)
                })

                # Update visible report
                log_internal_event(f"[RECURSE] Storing report for [{task.title}] in shared state.")
                self.state.tasks[self.state.current.title].output = prediction.report

                # # Review if root task
                # if self.state.current == self.state.root:
                #     log_internal_event(f"[RECURSE] Waiting for review of root task: [{self.state.current.title}]")
                #     await self.state.situation_event.wait()
                #     self.state.situation_event.clear()  # signal backend

                #     # Check if last message is a user review
                #     if len(self.state.memory) > 1 and self.state.memory[-1]["source"] == "user":
                #         raise dspy.LMError(message="User had something to say, keep agent running.")

                #     # original_situation = self.state.situation.copy()    # shallow copy, references to memories are still shared
                #     # self.state.situation = {
                #     #     "type": "review",
                #     #     "memories": {
                #     #         awakened: self.state.tasks[awakened].memory
                #     #         for awakened in self.awakened_list
                #     #     },
                #     #     "task": task.title,
                #     #     "output": prediction.report
                #     # }

                #     # log_internal_event(f"[SITUATION] {self.state.situation}")
                #     # await self.state.situation_event.wait()
                #     # self.state.situation = original_situation       # clear situation so backend knows
                #     # self.state.situation_event.clear()  # signal backend
                #     # if self.state.resolution:
                #     #     log_internal_event(f"[RECURSE] Storing user task review: [{self.state.resolution}] in memory.")
                #     #     self.state.current.memory += [
                #     #         {
                #     #             "task": self.state.current.title,
                #     #             "source": "directive",
                #     #             "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
                #     #             "input": self.state.current.output,
                #     #             "output": self.state.resolution,
                #     #             "procedural": True
                #     #         }
                #     #     ]
                #     #     raise dspy.LMError(message="User was not satisfied, retrying.")

            except (dspy.LMError, dspy.AdapterParseError) as e:
                log_error(f"DSPy LM Error: {e}")
                dspy.inspect_history()
                # Retry a bunch of times (LLM backend might be flaky)
                if retries > 0:
                    await asyncio.sleep(3)
                    # self.state.tasks[task.title]["trajectory"] = [] # reset trajectory
                    # Retry failing agents
                    prediction = await self.recurse(
                        module=module,
                        task=task,
                        retries=retries-1,
                    )
                else:
                    # Try to recover from failing agent (typically we get here after repeated context overflows)
                    prediction = dspy.Prediction(report=f"The step ({task.task}) was unable to complete because it is too complex.")

        # # Restore parent, going up
        # self.state.current = parent
        return prediction

    # async def escalate(self, questions: list[str]):
    #     """
    #     Escalate with clear reasons, when faced with blocking issues and unable to complete the task.
    #     """
    #     update_action_metrics(state=self.state, action_count=1)
    #     # Escalate to the user for guidance when unable to fully complete the task.
    #     try:
    #         answers = []
    #         for question in questions:
    #             # Trigger situation, await for user response
    #             self.state.situation = {"type": "question", "parent": self.state.current.title, "question": question}
    #             log_internal_event(f"[SITUATION] {json.dumps(self.state.situation, indent=4)}")
    #             await self.state.situation_event.wait()
    #             self.state.situation = {}      # clear situation so backend knows
    #             answer = self.state.resolution
    #             self.state.situation_event.clear()

    #             # Update examples dataset
    #             # self.state.qna[question] = {"kind": self.state.current.kind, "content": "User: "+answer}
    #             # self.state.qna[question] = {"title": self.state.current.title, "content": "User: "+answer}
    #             self.state.tasks[self.state.parent.title].memory += [
    #                 json.dumps({
    #                     "question": question,
    #                     "answer": "User: "+answer
    #                 })
    #             ]
    #             # Signal that task needs refinement
    #             self.state.tasks[self.state.parent.title]["tier"] = 0
    #             # log_internal_event(f"[RCS] {self.state.qna}")
    #             log_internal_event(f"[RCS] Updated QnA for [{self.state.current.title}]: {self.state.tasks[self.state.parent.title].memory}")
    #             answers += [{"question": question, "answer": answer}]
    #     except Exception as e:
    #         log_error(f"User error: {e}")
    #         self.state.error = f"User escalation is failing, this is most likely a bug: {e}"
    #         raise e
    #     return answers

    def build_procedural_memory(self):
        """Recursively crawl the tree and build the procedural memory"""
        # Root memory also contains fragments of episodes (historical), but the automation only propagates the procedural
        # episode fragments are treated elsewhere to ask questions such as ("what was seen 10 years ago?")
        # we lose the actual trajectory of each run, but that's ok because sticking exactly to previous trajectories can propagate hallucinations
        # these systems are non-deterministic, so let's stop treating them as if they were not. Rigid structures are there only to amplify hallucinations.
        # btw humans are non-deterministic too, so agents do have a chance
        return [memory for memory in self.state.root.memory if memory.get("procedural")]

        # procedural_memory = [
        #     memory
        #     for memory in task.memory
        #     if memory["procedural"]
        # ]
        # for child in task.children:
        #     procedural_memory += self.build_procedural_memory(task=child)
        # return procedural_memory

    def build_episodic_memory(self, task: Task):
        """
        Rebuild episodic memory for agent, in dspy.History compatible format.
        Combines previous sub-agent reports and current time.
        """
        log_internal_event(f"[RCS] Rebuilding working memory for RAG of task [{task.title}]")
        timestamp = datetime.datetime.now(datetime.UTC).isoformat()
        info = [
            {"task": task.title, "source": "observation", "timestamp": timestamp, "input": "current_time", "output": timestamp}
        ]
        info += [
            {"task": task.title, "source": "observation", "timestamp": self.state.tasks[awakened].timestamp, "input": awakened, "output": self.state.tasks[awakened].output}
            for awakened in self.awakened_list
        ]
        # info = [
        #     {
        #         "tool_calls": {
        #             "tool_calls": [
        #                 {
        #                     "id": "current_time",
        #                     "call_id": "current_time",
        #                     "name": "current_time",
        #                     "args": {}
        #                     # "value": datetime.datetime.now(datetime.UTC).isoformat()
        #                 }
        #             ],
        #             "tool_call_results": [
        #                 {
        #                     "call_id": "current_time",
        #                     "name": "current_time",
        #                     "value": datetime.datetime.now(datetime.UTC).isoformat(),
        #                     "is_error": False
        #                 }
        #             ]
        #         }
        #     }
        # ]
        # if len(self.awakened_list) > 0:
        #     info += [
        #         {
        #             "tool_calls": {
        #                 "tool_calls": [
        #                     {
        #                         "id": awakened,
        #                         "name": awakened,
        #                         "args": {}
        #                     }
        #                     for awakened in self.awakened_list
        #                 ],
        #                 "tool_call_results": [
        #                     {
        #                         "call_id": awakened,
        #                         "name": awakened,
        #                         "value": self.state.tasks[awakened].get("report")
        #                     }
        #                     for awakened in self.awakened_list
        #                 ]
        #             }
        #         }
        #     ]
        # info += self.state.tasks[self.state.parent.title].memory        # import dataset from parent
        log_internal_event(f"[RCS] Episodic memory: {json.dumps(info, indent=4)}")
        return info

    # def is_task_expired(self, title: str):
    #     """Tell if a task is expired"""
    #     log_internal_event(f"[RCS] Expiration check for {title}")
    #     if self.state.tasks.get(title) and self.state.tasks[title].get("report") and self.state.tasks[title].get("timestamp"):
    #         # Determine expiration time of cached report
    #         expiration_time = (
    #             datetime.datetime.fromisoformat(self.state.tasks[title]["timestamp"]) +
    #             datetime.timedelta(minutes=self.state.tasks[title]["ttl"])
    #         )
    #         # If current date is not yet past expiration time, cache is valid and report generation is skipped for this turn
    #         if datetime.datetime.now(datetime.UTC) <= expiration_time:
    #             log_internal_event(f"[AGENTS] Cached [{title}] within TTL")
    #             return False
    #         else:
    #             log_internal_event(f"[AGENTS] Cached [{title}] TTL expired")
    #             return True
    #     else:
    #         return True

    # def chat(self):
    #     """
    #     Standard chat with DSPy
    #     """
    #     class QA(dspy.Signature):
    #         question: str = dspy.InputField()
    #         history: dspy.History = dspy.InputField()
    #         answer: str = dspy.OutputField()

    #     predict = dspy.Predict(QA)
    #     history = dspy.History(messages=[])
    #     while True:
    #         question = input("Type your question, end conversation by typing 'finish': ")
    #         if question == "finish":
    #             break
    #         outputs = predict(question=question, history=history)
    #         print(f"\n{outputs.answer}\n")
    #         history.messages.append({"question": question, **outputs})
