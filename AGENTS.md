# Repository Guidelines

## Project Structure and Coursework

The root contains [КР__Интернет_программирование.pdf](КР__Интернет_программирование.pdf), the course guide for a full-stack web application. Appendix 4 lists the individual assignment variants. Confirm the assigned variant before defining features or choosing a stack. Appendix 2 outlines the required report sections.

The workspace currently has no application source, tests, or application assets. When implementation begins, document the frontend and backend entry points and the locations of tests and assets in the README. Keep editor session state under `.vscode/` out of coursework changes.

## Build and Local Development

There are currently no application build, run, or test commands. To read the course guide in a terminal with Poppler installed, run `pdftotext -layout 'КР__Интернет_программирование.pdf' -`. When adding an application, document its prerequisites and the exact commands to install dependencies, build, start, stop, and test it.

## Coding Style and Naming

Follow the chosen language's standard indentation and naming conventions. Use consistent spacing and descriptive identifiers. Explain the purpose of non-obvious code in comments. Validate user input and make errors easy to understand. Document formatter and linter commands if the project adopts them.

## Testing

The course guide calls for checking components individually and exercising the complete application across its supported modes and input ranges. Record a reproducible control example with sample inputs, steps, and expected results. Include invalid-input cases when testing validation. The workspace has no configured test framework or coverage target.

## Commits and Pull Requests

Git history is unavailable in this workspace. Use short, imperative commit subjects such as `Document the control example`. In a pull request, summarize the assignment requirement addressed and explain how you verified the change. Link the relevant issue if one exists and include screenshots for visible interface changes.
