import os
import yaml

from dataclasses import dataclass

@dataclass
class ChecklistParams:
    few_shot: bool = True
    rationale: bool = True

class PromptBuilder:
    def __init__(self, checklist_path: str, prompts_path: str):
        self.checklist = self.__load_checklist(checklist_path)
        self.prompts = self.__load_prompts(prompts_path)

    def get_prompt_builder_fn(self, params: ChecklistParams) -> callable:
        def prompt_builder_fn(text: str) -> dict[str, list[dict]]:
            prompts = {}
            for question_name, question in self.checklist.items():
                if params.rationale is True:
                    system_message = self.prompts['system_prompt']['w_rationale'] \
                        .format(question=question['question'], rationale=question['rationale'])
                else:
                    system_message = self.prompts['system_prompt']['wout_rationale'] \
                        .format(question=question['question'])

                # System prompt with question (and rationale)
                messages = [{"role": "system", "content": system_message}]

                if params.few_shot is True:
                    for f in question['few-shot'].values():
                        messages.append({
                            "role": "user",
                            "content": self.prompts["user_prompt"].format(text=f['sample'], question=question['question'])
                        })
                        messages.append({"role": "assistant", "content": f['answer']})

                # Actual text to classify
                messages.append({
                    "role": "user",
                    "content": self.prompts["user_prompt"].format(text=text, question=question['question'])
                })

                prompts[question_name] = messages

            return prompts

        return prompt_builder_fn

    def __load_checklist(self, checklist_path: str) -> list[dict[str, str]]:
        questions = dict()

        for q_path in os.listdir(checklist_path):
            with open(os.path.join(checklist_path, q_path), 'r') as f:
                question = yaml.safe_load(f)
            questions[q_path.split('.')[0]] = question

        return questions

    def __load_prompts(self, prompts_path: str) -> dict[str, str]:
        with open(prompts_path, 'r') as f:
            prompts = yaml.safe_load(f)
        return prompts