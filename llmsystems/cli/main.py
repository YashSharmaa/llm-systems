"""
Command-line interface for LLM-Systems

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
import click
import asyncio
import sys
from pathlib import Path

from llmsystems import __version__
from llmsystems.config.loader import load_system
from llmsystems.observability.logging_config import setup_logging


@click.group()
@click.version_option(version=__version__)
@click.option('--verbose', '-v', is_flag=True, help='Enable verbose logging')
@click.option('--log-file', type=str, help='Log file path')
def cli(verbose, log_file):
    """LLM-Systems: Hierarchical Multi-Agent LLM System Architecture"""
    level = "DEBUG" if verbose else "INFO"
    setup_logging(level=level, log_file=log_file)


@cli.command()
@click.argument('config_file', type=click.Path(exists=True))
@click.option('--input', '-i', 'task_input', required=True, help='Task to execute')
@click.option('--output', '-o', type=click.Path(), help='Output file for result')
def run(config_file, task_input, output):
    """
    Run a multi-agent system with a task

    Example:
        llmsys run config.yaml --input "Research AI trends in 2024"
    """
    click.echo(f"Loading system from: {config_file}")

    try:
        # Load system
        system = load_system(config_file)

        click.echo(f"System loaded: {len(system.agents)} agents")
        click.echo(f"Top agent: {system.top_agent.name}")
        click.echo()

        # Run task
        click.echo(f"Executing task: {task_input}")
        click.echo("=" * 60)

        result = asyncio.run(system.run(task_input))

        click.echo("=" * 60)
        click.echo("\nResult:")
        click.echo(result)

        # Save output if specified
        if output:
            Path(output).write_text(result)
            click.echo(f"\nResult saved to: {output}")

    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        if click.get_current_context().obj and click.get_current_context().obj.get('verbose'):
            import traceback
            traceback.print_exc()
        sys.exit(1)


@cli.command()
@click.argument('config_file', type=click.Path(exists=True))
def chat(config_file):
    """
    Start an interactive chat session with a multi-agent system

    Example:
        llmsys chat config.yaml
    """
    click.echo(f"Loading system from: {config_file}")

    try:
        # Load system
        system = load_system(config_file)

        click.echo(f"System loaded: {len(system.agents)} agents")
        click.echo(f"Top agent: {system.top_agent.name}")
        click.echo()
        click.echo("Interactive Chat Mode")
        click.echo("Type 'exit', 'quit', or Ctrl+C to exit")
        click.echo("=" * 60)

        # Chat loop
        while True:
            try:
                user_input = click.prompt("\nYou", type=str)

                if user_input.lower() in ['exit', 'quit', 'q']:
                    click.echo("Goodbye!")
                    break

                # Execute
                result = asyncio.run(system.run(user_input))

                click.echo(f"\n{system.top_agent.name}: {result}")

            except (KeyboardInterrupt, EOFError):
                click.echo("\nGoodbye!")
                break

    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.argument('config_file', type=click.Path(exists=True))
def validate(config_file):
    """
    Validate a configuration file

    Example:
        llmsys validate config.yaml
    """
    click.echo(f"Validating configuration: {config_file}")

    try:
        from llmsystems.config.loader import load_config

        config = load_config(config_file)

        click.echo("✓ Configuration is valid")
        click.echo(f"\nSystem: {config.name}")
        if config.description:
            click.echo(f"Description: {config.description}")
        click.echo(f"Agents: {len(config.agents)}")
        click.echo(f"LLM Providers: {len(config.llm_providers)}")
        click.echo(f"Tools: {len(config.tools)}")
        click.echo(f"Top Agent: {config.top_agent}")

    except Exception as e:
        click.echo(f"✗ Configuration is invalid: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.argument('output_file', type=click.Path())
@click.option('--type', 'template_type', type=click.Choice(['simple', 'research', 'code']),
              default='simple', help='Template type')
def init(output_file, template_type):
    """
    Create a new configuration file from a template

    Example:
        llmsys init my_system.yaml --type simple
    """
    templates = {
        'simple': _get_simple_template(),
        'research': _get_research_template(),
        'code': _get_code_template(),
    }

    template = templates[template_type]

    Path(output_file).write_text(template)
    click.echo(f"Created {template_type} template: {output_file}")
    click.echo("\nEdit the file and run with:")
    click.echo(f"  llmsys run {output_file} --input 'Your task here'")


def _get_simple_template():
    """Get simple system template"""
    return """name: simple_system
description: A simple single-agent system

llm_providers:
  default:
    type: openai
    model: gpt-4
    # api_key: ${OPENAI_API_KEY}  # Set via environment variable

tools:
  calculator:
    type: calculator

agents:
  - name: Assistant
    type: worker
    role: helpful assistant
    llm: default
    tools: [calculator]

top_agent: Assistant
"""


def _get_research_template():
    """Get research system template"""
    return """name: research_system
description: Multi-agent research and writing system

llm_providers:
  default:
    type: openai
    model: gpt-4

tools:
  web_search:
    type: WebSearch
  calculator:
    type: calculator

agents:
  - name: Researcher
    type: worker
    role: information researcher
    llm: default
    tools: [web_search]

  - name: Analyst
    type: worker
    role: data analyst
    llm: default
    tools: [calculator]

  - name: Writer
    type: worker
    role: content writer
    llm: default

  - name: Coordinator
    type: coordinator
    llm: default
    children: [Researcher, Analyst, Writer]

top_agent: Coordinator
"""


def _get_code_template():
    """Get code generation system template"""
    return """name: code_system
description: Multi-agent code generation and testing system

llm_providers:
  default:
    type: openai
    model: gpt-4

tools:
  code_executor:
    type: PythonREPL

agents:
  - name: Coder
    type: worker
    role: Python code generator
    llm: default
    tools: [code_executor]

  - name: Tester
    type: worker
    role: code tester
    llm: default
    tools: [code_executor]

  - name: CodeCoordinator
    type: coordinator
    llm: default
    children: [Coder, Tester]

top_agent: CodeCoordinator
"""


if __name__ == '__main__':
    cli()
