import Fourier.StaircaseRoutingEvents

/-!
# Reusing one tape and one bank for all nodes of a routing tree

A small gather is embedded at the beginning of the two banks. This
preserves the parked records beyond the active region, even if the two
children use different permutations of the same prefix.
-/

namespace Fourier.Staircase.Routing
open CliffordT CliffordT.Boolean

variable {n c k s m r : ℕ}

def scanWires (n r : ℕ) (space : k ≤ c) (cap : m ≤ s) :
    Fin (n+k+m*r) ↪ Fin (n+c+s*r) where
  toFun := Fin.addCases (fun j => (j.castLE (Nat.add_le_add_left space n)).castAdd (s*r))
    (fun j => Fin.natAdd (n+c) (j.castLE (Nat.mul_le_mul_right r cap)))
  inj' := by
    intro a b h
    cases a using Fin.addCases <;> cases b using Fin.addCases <;>
      simp only [Fin.addCases_left,Fin.addCases_right,Fin.ext_iff,Fin.val_castAdd,
        Fin.val_natAdd,Fin.val_castLE] at h ⊢ <;> omega

@[simp] theorem scan_control (space : k ≤ c) (cap : m ≤ s) (j : Fin (n+k)) :
    scanWires n r space cap (j.castAdd (m*r)) =
      (j.castLE (Nat.add_le_add_left space n)).castAdd (s*r) := by simp [scanWires]

@[simp] theorem scan_payload (space : k ≤ c) (cap : m ≤ s) (i : Fin m) (j : Fin r) :
    scanWires n r space cap (port (n+k) i j) = port (n+c) (i.castLE cap) j := by
  simp only [scanWires,Function.Embedding.coeFn_mk,port,Fin.addCases_right]
  simp [finProdFinEquiv]

theorem restriction (space : k ≤ c) (cap : m ≤ s) (x : Bits n) (y : ℕ → Bits r) :
    image s c x y ∘ scanWires n r space cap = image m k x y := by
  funext j
  cases j using Fin.addCases with
  | left j =>
    rw [Function.comp_apply,scan_control]
    simp [image,layout,j.isLt.not_ge, (j.isLt.trans_le (Nat.add_le_add_left space n)).not_ge]
  | right j =>
    obtain ⟨⟨a,b⟩,rfl⟩ := finProdFinEquiv.surjective j
    change image s c x y (scanWires n r space cap (port (n+k) a b)) =
      image m k x y (port (n+k) a b)
    rw [scan_payload,payload,payload]; rfl

theorem Moves.placeScan {π : Equiv.Perm ℕ} {x : Bits n} {w : Circuit (n+k+m*r)}
    (h : Moves (r := r) m k x π w) (space : k ≤ c) (cap : m ≤ s)
    (fixed : ∀ i, m ≤ i → π i = i) :
    Moves (r := r) s c x π (place (scanWires n r space cap) w) := by
  intro y
  apply place_basis
  · intro j hj
    cases j using Fin.addCases with
    | left j => exact layout_below _ _ _ _ j.isLt
    | right j =>
      obtain ⟨⟨a,b⟩,rfl⟩ := finProdFinEquiv.surjective j
      have ha : m ≤ a.val := by
        by_contra! lt
        exact hj ⟨port (n+k) (⟨a.val,lt⟩ : Fin m) b,scan_payload space cap _ _⟩
      change image s c x y (port (n+c) a b) = image s c x (y ∘ π) (port (n+c) a b)
      rw [payload,payload,Function.comp_apply,fixed _ ha]
  · rw [restriction,restriction]; exact h y

namespace Join
open Boolean.Arithmetic
variable {h d b t D C : ℕ} (B : Gather.Bank n k h d b)

theorem fixed (x : Bits n) (hz : B.tape.values x B.z = false)
    (i : ℕ) (hi : 2^h ≤ i) : route B x i = i := by
  rw [route_eq B x hz]
  apply Comparator.route_outside
  intro g hg
  obtain ⟨a,ha,u,hu,rfl,_⟩ := Comparator.sort_support h id g hg
  exact ⟨show i ≠ a by omega,show i ≠ u by omega⟩

def onBank (r : ℕ) (space : scratch h d b k ≤ c) (cap : 2^h ≤ s) :=
  place (scanWires n r space cap) (move B r)

theorem onBank_moves (x : Bits n) (hz : B.tape.values x B.z = false)
    (r : ℕ) (space : scratch h d b k ≤ c) (cap : 2^h ≤ s) :
    Moves (r := r) s c x (route B x) (onBank B r space cap) :=
  (moves B x r).placeScan space cap (fixed B x hz)

/-- The space and work to expand the intervals into the immutable name
program are both charged. The factor four allows a second operand bank
at leaves followed by rounding to a power of two. -/
structure Sizes (t D C h d b r k : ℕ) : Prop where
  scanned : 2^h ≤ 4*t
  levels : h+1 ≤ D
  record : d+b+r+1 ≤ D
  expand : k ≤ t*(C*D^4)

namespace Sizes

variable (a : Sizes t D C h d b r k)

include a in
theorem factor :
    2^h*(h+1)^2*(d+b+r+1) ≤ 4*t*D^4 := by
  have hd : 1 ≤ D := (Nat.le_add_left _ _).trans a.levels
  have hh := Nat.mul_le_mul (Nat.mul_le_mul a.scanned
    (Nat.pow_le_pow_left a.levels 2)) a.record
  refine hh.trans ?_
  have hd' := Nat.mul_le_mul_left (4*t*D^3) hd
  convert hd' using 1 <;> ring

include a in
theorem work_placed (space : scratch h d b k ≤ c) (cap : 2^h ≤ s) :
    2 * (onBank B r space cap).length ≤ t * ((60*C+15200)*D^4) := by
  rw [onBank,place_length]
  linarith only [gates B r,a.expand,a.factor]

include a in
theorem memory : scratch h d b k ≤ t * ((C+248)*D^4) := by
  have f := Nat.mul_le_mul_left (2^h*(h+1)^2) (by omega : d+b+1 ≤ d+b+r+1)
  linarith only [scratch_bound h d b k,a.expand,a.factor,f]

end Sizes
end Join

end Fourier.Staircase.Routing
