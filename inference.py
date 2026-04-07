import os
import requests  # type: ignore
from openai import OpenAI  # type: ignore

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-3.5-turbo")
HF_TOKEN = os.getenv("HF_TOKEN")

# Optional -  if you use from_docker_image():
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME")

def run_inference():
    client_kwargs = {}
    if API_BASE_URL:
        client_kwargs['base_url'] = API_BASE_URL
        
    client = OpenAI(api_key=HF_TOKEN, **client_kwargs)
    
    # OpenEnv normally runs the environment at localhost:8000
    env_url = "http://localhost:8000"
    
    tasks = ["easy", "medium", "hard"]
    
    for task_id in tasks:
        print("[START]")
        
        # 1. Reset Environment
        try:
            resp = requests.post(f"{env_url}/reset", json={"task_id": task_id})
            resp.raise_for_status()
            env_state = resp.json()
        except Exception as e:
            print(f"Error connecting to environment: {e}")
            continue
            
        observation = env_state.get("observation", {})
        email_text = observation.get("email", "")
        
        print("[STEP]")
        
        # 2. Agent Logic
        prompt = f"""You are an email classifier agent. 
        Categorize the following email strictly into exactly one of these labels: 'spam', 'important', or 'support'. 
        Output only the single word label.

        Email: "{email_text}"
        """
        
        label = "spam" # default fallback
        try:
            completion = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0
            )
            agent_output = completion.choices[0].message.content.strip().lower()
            
            # Map agent output properly
            for possible_label in ["spam", "important", "support"]:
                if possible_label in agent_output:
                    label = possible_label
                    break
        except Exception as e:
            # Fallback label in case of model error/unauthorized to not crash score reporting
            pass
            
        # 3. Step Environment
        try:
            step_resp = requests.post(f"{env_url}/step", json={"label": label})
            step_resp.raise_for_status()
            step_data = step_resp.json()
        except Exception as e:
            print(f"Error stepping environment: {e}")
            continue
            
        reward = step_data.get("reward", 0.0)
        
        print(f"[END] Task: {task_id}, Score: {reward}")

if __name__ == "__main__":
    run_inference()
