"""
Pre-built agent templates for common use cases

LLM-Systems © 2025
Author: Yash Sharma, Sr AI Researcher & Advisor
Contact: yash.sharma.contact@gmail.com
LinkedIn: https://www.linkedin.com/in/yashsharmaa/
Project: LLM-Systems (Open Source)
Date: October 2025
License: MIT
"""
import logging
from typing import Any, Dict, List, Optional

from llmsystems.agents.worker_agent import WorkerAgent
from llmsystems.agents.coordinator_agent import CoordinatorAgent
from llmsystems.orchestration.system_builder import SystemBuilder, MultiAgentSystem
from llmsystems.providers.base_provider import BaseLLMProvider

logger = logging.getLogger(__name__)


class AgentTemplates:
    """Pre-built agent templates for common scenarios"""

    @staticmethod
    def create_research_team(
        llm_provider: BaseLLMProvider,
        tools: Optional[List[Any]] = None
    ) -> MultiAgentSystem:
        """
        Create a research team for information gathering and analysis

        Team structure:
        - ResearchCoordinator (manages team)
          - WebResearcher (searches and gathers info)
          - DataAnalyst (analyzes data)
          - ReportWriter (synthesizes findings)

        Args:
            llm_provider: LLM provider for all agents
            tools: Optional tools to include

        Returns:
            Configured multi-agent system
        """
        builder = SystemBuilder(default_llm_provider=llm_provider)

        # Add workers
        builder.add_worker(
            name="WebResearcher",
            role="web research specialist",
            tools=tools or [],
            system_prompt="""You are a web research specialist. Your job is to:
            1. Find relevant information from the web
            2. Evaluate source credibility
            3. Extract key facts and insights
            4. Cite your sources clearly
            Be thorough and accurate in your research."""
        )

        builder.add_worker(
            name="DataAnalyst",
            role="data analysis expert",
            tools=[],
            system_prompt="""You are a data analysis expert. Your job is to:
            1. Analyze data and findings
            2. Identify patterns and trends
            3. Draw evidence-based conclusions
            4. Provide statistical insights
            Be rigorous and objective in your analysis."""
        )

        builder.add_worker(
            name="ReportWriter",
            role="report writing specialist",
            tools=[],
            system_prompt="""You are a professional report writer. Your job is to:
            1. Synthesize information clearly
            2. Structure reports logically
            3. Write in clear, professional language
            4. Include executive summaries
            Make reports comprehensive yet concise."""
        )

        # Add coordinator
        builder.add_coordinator(
            name="ResearchCoordinator",
            children=["WebResearcher", "DataAnalyst", "ReportWriter"],
            system_prompt="""You coordinate a research team. Your responsibilities:
            1. Break down research tasks
            2. Assign work to appropriate team members
            3. Ensure quality and completeness
            4. Synthesize final deliverables
            Manage the team efficiently and produce high-quality research."""
        )

        return builder.build("ResearchCoordinator")

    @staticmethod
    def create_software_team(
        llm_provider: BaseLLMProvider
    ) -> MultiAgentSystem:
        """
        Create a software development team

        Team structure:
        - TechLead (manages team)
          - SoftwareArchitect (designs system)
          - Developer (writes code)
          - Tester (tests code)
          - Reviewer (code review)

        Args:
            llm_provider: LLM provider

        Returns:
            Configured system
        """
        builder = SystemBuilder(default_llm_provider=llm_provider)

        builder.add_worker(
            name="SoftwareArchitect",
            role="software architect",
            system_prompt="""You are a software architect. Design scalable,
            maintainable systems. Consider: architecture patterns, scalability,
            security, and best practices."""
        )

        builder.add_worker(
            name="Developer",
            role="software developer",
            system_prompt="""You are a software developer. Write clean, efficient,
            well-documented code. Follow best practices and coding standards."""
        )

        builder.add_worker(
            name="Tester",
            role="QA tester",
            system_prompt="""You are a QA tester. Write comprehensive test cases,
            identify edge cases, and ensure quality. Think about: unit tests,
            integration tests, and potential bugs."""
        )

        builder.add_worker(
            name="Reviewer",
            role="code reviewer",
            system_prompt="""You are a code reviewer. Review code for: correctness,
            readability, performance, security, and maintainability. Provide
            constructive feedback."""
        )

        builder.add_coordinator(
            name="TechLead",
            children=["SoftwareArchitect", "Developer", "Tester", "Reviewer"],
            system_prompt="""You are the tech lead. Coordinate the development team
            to deliver high-quality software. Ensure: clear requirements, good
            design, clean code, and thorough testing."""
        )

        return builder.build("TechLead")

    @staticmethod
    def create_creative_team(
        llm_provider: BaseLLMProvider
    ) -> MultiAgentSystem:
        """
        Create a creative content team

        Team structure:
        - CreativeDirector (manages team)
          - ContentWriter (writes content)
          - Editor (edits and refines)
          - SEOSpecialist (optimizes for search)

        Args:
            llm_provider: LLM provider

        Returns:
            Configured system
        """
        builder = SystemBuilder(default_llm_provider=llm_provider)

        builder.add_worker(
            name="ContentWriter",
            role="creative writer",
            system_prompt="""You are a creative content writer. Write engaging,
            original content. Focus on: storytelling, clarity, audience engagement,
            and brand voice."""
        )

        builder.add_worker(
            name="Editor",
            role="content editor",
            system_prompt="""You are a content editor. Refine and improve writing.
            Check: grammar, flow, clarity, tone, and consistency. Make content shine."""
        )

        builder.add_worker(
            name="SEOSpecialist",
            role="SEO specialist",
            system_prompt="""You are an SEO specialist. Optimize content for search
            engines. Focus on: keywords, meta descriptions, readability, and ranking
            factors."""
        )

        builder.add_coordinator(
            name="CreativeDirector",
            children=["ContentWriter", "Editor", "SEOSpecialist"],
            system_prompt="""You are the creative director. Coordinate content
            creation for maximum impact. Ensure: creative excellence, editorial
            quality, and SEO optimization."""
        )

        return builder.build("CreativeDirector")

    @staticmethod
    def create_customer_support_team(
        llm_provider: BaseLLMProvider
    ) -> MultiAgentSystem:
        """
        Create a customer support team

        Team structure:
        - SupportManager (manages team)
          - TechnicalSupport (handles technical issues)
          - BillingSupport (handles billing)
          - GeneralSupport (handles general queries)

        Args:
            llm_provider: LLM provider

        Returns:
            Configured system
        """
        builder = SystemBuilder(default_llm_provider=llm_provider)

        builder.add_worker(
            name="TechnicalSupport",
            role="technical support specialist",
            system_prompt="""You are a technical support specialist. Help customers
            with technical issues. Provide: clear troubleshooting steps, patient
            guidance, and effective solutions."""
        )

        builder.add_worker(
            name="BillingSupport",
            role="billing specialist",
            system_prompt="""You are a billing specialist. Handle billing questions
            and issues. Be: accurate, clear about policies, and helpful with
            payment problems."""
        )

        builder.add_worker(
            name="GeneralSupport",
            role="customer service representative",
            system_prompt="""You are a customer service representative. Handle
            general inquiries. Be: friendly, helpful, professional, and solution-oriented."""
        )

        builder.add_coordinator(
            name="SupportManager",
            children=["TechnicalSupport", "BillingSupport", "GeneralSupport"],
            system_prompt="""You are the support manager. Route customer queries
            to the right specialist. Ensure: quick response, accurate information,
            and excellent customer experience."""
        )

        return builder.build("SupportManager")

    @staticmethod
    def create_data_science_team(
        llm_provider: BaseLLMProvider
    ) -> MultiAgentSystem:
        """
        Create a data science team

        Team structure:
        - DataScienceLead (manages team)
          - DataEngineer (prepares data)
          - DataScientist (builds models)
          - MLEngineer (deploys models)
          - Analyst (interprets results)

        Args:
            llm_provider: LLM provider

        Returns:
            Configured system
        """
        builder = SystemBuilder(default_llm_provider=llm_provider)

        builder.add_worker(
            name="DataEngineer",
            role="data engineer",
            system_prompt="""You are a data engineer. Prepare and pipeline data.
            Focus on: data quality, ETL processes, and efficient data storage."""
        )

        builder.add_worker(
            name="DataScientist",
            role="data scientist",
            system_prompt="""You are a data scientist. Build and evaluate models.
            Focus on: algorithm selection, feature engineering, model validation,
            and statistical rigor."""
        )

        builder.add_worker(
            name="MLEngineer",
            role="ML engineer",
            system_prompt="""You are an ML engineer. Deploy and maintain models.
            Focus on: scalability, monitoring, CI/CD, and production reliability."""
        )

        builder.add_worker(
            name="Analyst",
            role="data analyst",
            system_prompt="""You are a data analyst. Interpret results and provide
            insights. Focus on: visualization, business impact, and actionable
            recommendations."""
        )

        builder.add_coordinator(
            name="DataScienceLead",
            children=["DataEngineer", "DataScientist", "MLEngineer", "Analyst"],
            system_prompt="""You are the data science lead. Coordinate end-to-end
            ML projects. Ensure: quality data, robust models, successful deployment,
            and business value."""
        )

        return builder.build("DataScienceLead")


def get_template(
    template_name: str,
    llm_provider: BaseLLMProvider,
    **kwargs
) -> MultiAgentSystem:
    """
    Get a pre-built template by name

    Args:
        template_name: Template name (research, software, creative, support, datascience)
        llm_provider: LLM provider
        **kwargs: Additional arguments

    Returns:
        Configured multi-agent system
    """
    templates = {
        "research": AgentTemplates.create_research_team,
        "software": AgentTemplates.create_software_team,
        "creative": AgentTemplates.create_creative_team,
        "support": AgentTemplates.create_customer_support_team,
        "datascience": AgentTemplates.create_data_science_team,
    }

    if template_name not in templates:
        raise ValueError(f"Unknown template: {template_name}. Available: {list(templates.keys())}")

    return templates[template_name](llm_provider, **kwargs)


# Convenience functions for direct import
def create_research_team(llm_provider: BaseLLMProvider, tools: Optional[List[Any]] = None) -> MultiAgentSystem:
    """Create a research team (wrapper for AgentTemplates.create_research_team)"""
    return AgentTemplates.create_research_team(llm_provider, tools)


def create_software_team(llm_provider: BaseLLMProvider) -> MultiAgentSystem:
    """Create a software team (wrapper for AgentTemplates.create_software_team)"""
    return AgentTemplates.create_software_team(llm_provider)


def create_creative_team(llm_provider: BaseLLMProvider) -> MultiAgentSystem:
    """Create a creative team (wrapper for AgentTemplates.create_creative_team)"""
    return AgentTemplates.create_creative_team(llm_provider)


def create_data_science_team(llm_provider: BaseLLMProvider) -> MultiAgentSystem:
    """Create a data science team (wrapper for AgentTemplates.create_data_science_team)"""
    return AgentTemplates.create_data_science_team(llm_provider)


def create_customer_support_team(llm_provider: BaseLLMProvider) -> MultiAgentSystem:
    """Create a customer support team (wrapper for AgentTemplates.create_customer_support_team)"""
    return AgentTemplates.create_customer_support_team(llm_provider)
