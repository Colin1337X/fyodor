"""Exercise function-call and JSON assistant protocols without live accounts or UI input."""
import http.server
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts"))
import fyodor_agent as agent


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def respond(self,data):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_GET(self):
        assert self.path=="/v1/models"
        self.respond({"data":[{"id":"fixture"}]})

    def do_POST(self):
        assert self.path=="/v1/chat/completions"
        job = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((job,self.headers.get("Authorization")))
        message = {"content":"Completed"}
        if len(self.server.calls)==1:
            args = dict(path="greeting.txt",old="hello",new="snow leopard")
            if "tools" in job:
                message = dict(content=None,tool_calls=[dict(id="one",type="function",
                               function=dict(name="edit_file",arguments=json.dumps(args)))])
            else:
                message = dict(content=json.dumps(dict(tool="edit_file",arguments=args)))
        self.respond(dict(choices=[dict(message=message)]))


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        self.addCleanup(self.tmp.cleanup)

    def test_protocols(self):
        with http.server.HTTPServer(("127.0.0.1",0),Handler) as server:
            threading.Thread(target=server.serve_forever,daemon=True).start()
            try:
                endpoint = f"http://127.0.0.1:{server.server_port}/v1"
                for protocol in ["json","openai"]:
                    for answer in ["y","n"]:
                        server.calls = []
                        file = self.root/"greeting.txt"
                        file.write_bytes(b"hello\n")
                        child = subprocess.run([*COMMAND,"--protocol",protocol,"--workspace",self.root,
                                                "--endpoint",endpoint,"--key-env","TEST_AGENT_DUMMY",
                                                "--stdio-ui","--prompt","edit greeting"],
                                               text=True,capture_output=True,timeout=20,
                                               input=json.dumps({"answer":answer})+"\n",
                                               env=dict(os.environ,TEST_AGENT_DUMMY="temporary-fixture",FYODOR_MODEL=""))
                        self.assertEqual(child.returncode,0,child.stderr)
                        events = [json.loads(s) for s in child.stdout.splitlines()]
                        self.assertEqual(sum(item["type"]=="confirm" for item in events),1)
                        self.assertNotIn("temporary-fixture",child.stdout)
                        self.assertEqual(file.read_bytes(),b"snow leopard\n" if answer=="y" else b"hello\n")
                        self.assertEqual(len(server.calls),2 if answer=="y" else 1)
                        self.assertEqual(server.calls[0][1],"Bearer temporary-fixture")
                        if answer=="y":
                            message = server.calls[1][0]["messages"][-1]
                            self.assertIn("Wrote",message["content"])
                            if protocol=="openai":
                                self.assertEqual(message["tool_call_id"],"one")
            finally:
                server.shutdown()

    def test_live_fyodor_chat(self):
        if len(COMMAND)!=2:
            self.skipTest("Pass the installed fyodor executable for an authenticated CPU run")
        cli = Path(COMMAND[0]).resolve()
        server = cli.with_name("fyodor-backend"+cli.suffix)
        env = dict(os.environ,NYA_COMPUTE="cpu",NYA_CPU_THREADS="1",CUDA_VISIBLE_DEVICES="-1",
                   FYODOR_MODEL="")
        env.pop("FYODOR_STORE_PATH",None)
        data, model = self.root/"corpus", self.root/"tiny.gguf"
        data.write_text("Snow falls. "*10)
        subprocess.run([cli,"train","--compute","cpu","--data",data,"--output",model,
                        "--steps","35","--lr","0.02","--threads","1","--dimension","16","--ff","32",
                        "--layers","1","--heads","2","--kv-heads","1","--context","32768"],
                       env=env,check=True,timeout=30,stdout=subprocess.DEVNULL)
        with subprocess.Popen([server,"--bind","127.0.0.1","--port","0"],cwd=self.root,
                              env=env,stdout=subprocess.PIPE,text=True) as process:
            try:
                ready,host,port,token = process.stdout.readline().split()
                self.assertEqual([ready,host],["FYODOR_READY","127.0.0.1"])
                endpoint = f"http://127.0.0.1:{port}"
                env.update(FYODOR_API_BASE=endpoint+"/v1",FYODOR_API_KEY=token)
                with mock.patch.dict(os.environ,FYODOR_API_KEY=token):
                    connection = agent.Connection(endpoint,"FYODOR_API_KEY",None,20)
                connection.request("/api/v1/model/load",dict(path=str(model)))
                completed = subprocess.run([cli,"agent","--workspace",self.root,"--prompt","Describe snow."],
                                           input=b"",env=env,capture_output=True,timeout=50)
                self.assertEqual(completed.returncode,0,completed.stderr)
                self.assertIn(b"Contacting",completed.stdout)
                self.assertNotIn(token.encode(),completed.stdout)
                connection.request("/api/v1/shutdown",{})
                process.wait(timeout=10)
            finally:
                if process.poll() is None:
                    process.kill()

    def test_unsafe_urls(self):
        for url in ["http://example.org/v1","https://u:p@example.org","https://example.org/?secret=x",
                    "file:///tmp/api","http://localhost.evil.example/v1","http://127.0.0.1\\@example.org"]:
            with self.assertRaises(ValueError):
                agent.Connection(url,"MOCK",None,5)

    def test_workspace(self):
        for path in ["../escape","a/../x","C:/Windows/x","/etc/passwd",".git/config",".env.local",
                     "a.pem","foo:bar",r"..\x"]:
            with self.assertRaises(ValueError):
                agent.workspace_file(self.root,path)
        file = self.root/"example"
        file.write_text("x x")
        args = dict(path="example",old="x",new="y")
        with self.assertRaises(ValueError):
            agent.edit(self.root,args,lambda _:True)
        file.write_text("x")
        def change(_):
            file.write_text("interference")
            return True
        with self.assertRaises(ValueError):
            agent.edit(self.root,args,change)
        self.assertEqual(file.read_text(),"interference")

    def test_shell_denial_and_approval(self):
        api = agent.Connection("http://127.0.0.1","MOCK",None,1)
        a = agent.Agent(api,self.root,ask=lambda _:False)
        with mock.patch.object(agent,"terminal") as execute:
            with self.assertRaises(PermissionError):
                a.tool("terminal",{"command":"echo harmless"})
            execute.assert_not_called()
        a.ask = lambda _:True
        self.assertIn("harmless",a.tool("terminal",{"command":"echo harmless"}))

    def test_injection_and_remote_confirmation(self):
        self.assertNotIn("\x1b",agent.clean("\x1b[2Jfoo"))
        api = agent.Connection("https://fixture.invalid/v1","MOCK",None,1)
        (self.root/"note").write_text("sensitive")
        api.chat = mock.Mock(return_value={"content":json.dumps(
            dict(tool="read_file",arguments={"path":"note"}))})
        a = agent.Agent(api,self.root,ask=mock.Mock(side_effect=[True,False]),tell=lambda *_:None)
        a.turn("check")
        self.assertEqual(api.chat.call_count,1)
        self.assertNotIn("sensitive",str(a.messages))


if __name__=="__main__":
    COMMAND = ([sys.argv.pop(1),"agent"] if len(sys.argv)>1 else
               [sys.executable,"-I","-B",str(ROOT/"scripts/fyodor_agent.py")])
    unittest.main()
