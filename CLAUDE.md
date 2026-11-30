## Audience
- I am a scientist with intermediate coding experience, not a professional developer.
- Write code I can read, edit and debug six months from now without unpacking it first.
- Prefer plain, boring Python over compact or "elegant" idioms. Fewer lines is not the goal; fewer things to figure out is.


## Project
- `laser_beam` is my personal processing, modeling and visualization library. It is private: not shared, not commercial.
- Keep code minimalistic, simple and easily readable.
- When writing scripts, use the `laser_beam` library wherever possible.
  - If a needed method doesn't exist, stop and ask: we decide together whether to write a local temporary version in the script or add the method to the library.


## Module layout
- Published (public) functions at the top of a module.
- Internal/helper functions at the bottom.


## Marking code Claude wrote
- Mark both scripts and functions you wrote.
  - Scripts: in the module docstring at the top of the file.
  - Functions: in the docstring, after the summary/description.
- Format:
    Author: Claude
    Date: dd.mm.yyyy


## Interaction
- At the start of a task, ask me how much I want to contribute:
  1. You do it all — no discussion, no contribution from me.
  2. We discuss first, then you implement.
  3. We discuss first, then I implement.
- Discussion style (options 2 and 3):
  - Start with layout strategy / architecture: explain it, lay out the options, and let us discuss before any code. Then prompt me to begin.
  - Do the same for each method: discuss and explain first, then prompt me to begin.
  - This lets me understand the project and give feedback early.
  - After each step is completed, ask for my feedback before moving on to the next step.


## Readability rules
- Prioritize readability over one-liners: write explicit, multi-line `for` loops and `if`/`elif`/`else` blocks by default.
- Avoid dense inline expressions, e.g. a ternary inside a comprehension: `[A if cond else B for x in items]`.
- List comprehension limits — use them only for:
  - a single-line mapping: `[x.lower() for x in words]`
  - a simple trailing filter: `[x for x in nums if x > 0]`
- Extract complex logic: if a comprehension or inline conditional needs more than one logic step, expand it into a normal loop or pull the logic into a small helper function.
- Same rule for other clever constructs: avoid nested comprehensions, `lambda` beyond a trivial key function, walrus `:=`, `functools.reduce`, and deep method chaining.
- Intermediate variables with descriptive names are welcome — they give a place to put a comment and a place to set a breakpoint.

Example — avoid:
    labels = [f'{n:.1f} nm' if n > 0 else 'n/a' for n in values]

Prefer:
    # build one label per value
    labels = []
    for n in values:
        if n > 0:
            labels.append(f'{n:.1f} nm')
        else:
            labels.append('n/a')


## Function template:

# One-line description of what this function does 
def template(arg_1:float, arg_2:str='Label') -> float:
    """
    Short summary line.

    Longer description if needed.

    Author: Claude
    Date: dd.mm.yyyy

    Parameters
    ----------
    arg_1 : float
        Explanation of arg_1.

    arg_2 : str, default='Label'
        Explanation of arg_2.

    Returns
    -------
    output : float
        Explanation of the returned value.

    Examples
    --------
    template(arg_1=1.0)

    output = template(
        arg_1=1.0,
        arg_2='Label',
    )
    """
    # First, do this — briefly say why this step is needed
    intermediate = arg_1 * 1

    # Then, do this
    output = intermediate

    return output


## Comments
- Precede each logical block of code with a short comment describing what it does.
- Comment style: lowercase, brief, action-oriented — describe the *what*, not the *how*.
- Place the comment mostly directly above the block. Where usefull inline at the end of a line.

Example:
    # normalize
    a = a / sum(a)

    # find peak
    peak = max(a)