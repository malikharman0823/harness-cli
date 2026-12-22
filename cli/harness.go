// Optional one-shot client. Tool policy and implementation live in Python.
package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"strings"
)

func run() error {
	if len(os.Args) < 2 || len(os.Args) > 3 {
		return fmt.Errorf("usage: harness tools | harness NAME [JSON]")
	}
	args := json.RawMessage("{}")
	if len(os.Args) == 3 {
		args = json.RawMessage(os.Args[2])
	}
	if !json.Valid(args) {
		return fmt.Errorf("invalid JSON")
	}
	cmd := exec.Command("python", "-m", "cli.ipc")
	in, err := cmd.StdinPipe()
	if err != nil {
		return err
	}
	out, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	cmd.Stderr = os.Stderr
	if err = cmd.Start(); err != nil {
		return err
	}
	defer in.Close()
	writer := json.NewEncoder(in)
	if err = writer.Encode(map[string]any{"name": os.Args[1], "arguments": args}); err != nil {
		return err
	}
	decoder := json.NewDecoder(out)
	for {
		var event map[string]any
		if err = decoder.Decode(&event); err != nil {
			return err
		}
		if err = json.NewEncoder(os.Stdout).Encode(event); err != nil {
			return err
		}
		if event["kind"] == "result" {
			if err = cmd.Wait(); err != nil {
				return err
			}
			if event["status"] != "COMPLETED" {
				return fmt.Errorf("tool did not complete")
			}
			return nil
		}
		req, ok := event["request"].(map[string]any)
		if event["kind"] != "approval" || !ok {
			return fmt.Errorf("invalid approval request")
		}
		fmt.Fprint(os.Stderr, "Approve the exact request shown above? [y/N] ")
		reply, _ := bufio.NewReader(os.Stdin).ReadString('\n')
		id := ""
		if strings.EqualFold(strings.TrimSpace(reply), "y") {
			id, _ = req["execution_id"].(string)
		}
		if err = writer.Encode(map[string]string{"approve": id}); err != nil {
			return err
		}
	}
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
