# Git Hooks

This directory contains git hooks to enforce code quality standards.

## Pre-commit Hook

The pre-commit hook prevents commits that contain emoji or special unicode symbols in:
- Python files (.py)
- Markdown files (.md)
- YAML files (.yaml, .yml)
- Text files (.txt)
- Shell scripts (.sh)
- JSON files (.json)

### Installation

Run the installation script:

```bash
./hooks/install.sh
```

Or manually:

```bash
cp hooks/pre-commit .git/hooks/pre-commit
chmod +x .git/hooks/pre-commit
```

### What it checks

The hook blocks commits containing:
- Emoji (target, magnifying glass, lightning, etc.)
- Special arrows (right arrow, left arrow, up, down)
- Checkmarks (check symbols)
- X marks (cross symbols)
- Stars (filled and hollow stars)
- Geometric shapes (circles, diamonds, squares, etc.)

### Plain text alternatives

Instead of symbols, use:
- Checkmark -> YES or OK
- X mark -> NO or ERROR
- Arrow -> - or ->
- Emoji -> Remove or use descriptive text

### Example

**Blocked:**
```markdown
- [checkmark] Feature complete
- [rocket] Ready to deploy
```

**Allowed:**
```markdown
- YES Feature complete
- Ready to deploy
```

### Bypass (not recommended)

If you absolutely must commit with symbols (not recommended):

```bash
git commit --no-verify -m "message"
```

### Testing

Test the hook:

```bash
echo "Test [target emoji]" > test.txt
git add test.txt
git commit -m "test"
# Should be blocked
```

## Why this rule?

1. **Better compatibility** - Not all terminals/editors display emoji correctly
2. **Cleaner diffs** - Plain text is easier to read in diffs
3. **Professional** - Industry standard for technical documentation
4. **Searchable** - Plain text is easier to grep/search
5. **Consistent** - Everyone writes the same way

