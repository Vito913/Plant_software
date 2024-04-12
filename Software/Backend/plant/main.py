from multiprocessing import Process, Manager
from flagger import flagger
from ai import run_agent

if __name__ == "__main__":
    with Manager() as manager:
        flags = manager.dict()
        ai_process = Process(target=run_agent, args=(flags,))
        flagger_process = Process(target=flagger, args=(flags,))
        ai_process.start()
        flagger_process.start()
        ai_process.join()
        flagger_process.join()