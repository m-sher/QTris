"""Keep a hypothetical seven-bag order consistent as public pieces arrive."""

from hashlib import sha256

MODULUS = 2_147_483_647
MULTIPLIER = 16_807
BAG = (7, 3, 4, 5, 1, 2, 6)


def opening_world(pieces):
    opening = bytes((pieces[0], *pieces[2:]))
    digest = sha256(b"qtris-coupled-bag-v1" + opening).digest()
    return 1 + int.from_bytes(digest, "big") % (MODULUS - 1)


def next_bag(state):
    pieces = list(BAG)
    for top in range(6, 0, -1):
        state = state * MULTIPLIER % MODULUS
        index = (state - 1) * (top + 1) // (MODULUS - 1)
        pieces[top], pieces[index] = pieces[index], pieces[top]
    return pieces, state


def compatible_suffix(initial, observed_count, remainder):
    bag_index, observed_in_bag = divmod(observed_count, 7)
    expected = (7 - observed_in_bag) % 7
    if not 0 <= remainder < 128 or remainder.bit_count() != expected:
        raise ValueError("Public seven-bag remainder disagrees with the draw count")
    state = initial * pow(MULTIPLIER, 6 * bag_index, MODULUS) % MODULUS
    if not expected:
        return [], state
    order, next_state = next_bag(state)
    return [piece for piece in order if remainder & (1 << (piece - 1))], next_state


def builder(original, position, initial, lock):
    # One raw draw per lock plus the single extra draw when hold was first filled.
    observed = 6 + lock - 1 + bool(position.observation.pieces[1])
    if len(position.bag_remainders) != 1:
        raise ValueError("Coupled bag requires the public bag phase from reset")
    suffix, state = compatible_suffix(initial, observed, position.bag_remainders[0])

    def build(request, max_holes):
        world = original(request, max_holes)
        if request is not position:
            return world
        piece_type = type(world._active_piece.piece_type)
        world._next_bag = list(map(piece_type, suffix))
        world._tetrio_rng._t = state
        return world

    return build
