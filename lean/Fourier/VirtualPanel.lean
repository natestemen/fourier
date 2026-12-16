import Fourier.PanelChain

/-!
# The compressed virtual-panel identity on signed Young chains

The left and right boundary vectors may both be arbitrary. Only the
first tableau undergoes the target Young permutation, and the entire
second chain is unchanged. The readout is isometric with the full
orbit normalization and the action needs only table and active data.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Young.Cut.Panel.Series
open Contents Strip StripSeed DiagramWindow Equiv RectangleSchedule
open RectangleSchedule.Geometry RectangleSchedule.Edge

variable {N q r n k : ℕ} {R S : Type} (X : Series N r) (V : Series N q)

/-- A run label groups only positions within a single strip, apart
from singleton prefix positions. This allows further subdivision. -/
def Within (L : Fin N → R) : Prop :=
  ∀ a b, L a = L b → a = b ∨ ∃ i : Fin r,
    a ∈ Set.range (X.interval i).slot ∧ b ∈ Set.range (X.interval i).slot

def payload (z : Root) (t : SignedInduction.Path N) := X.wave z t.2

def moved (p : GroupN N) (z : Root) (t : SignedInduction.Path N) :=
  acts t.1 p (X.wave z) t.2

def pair (z w : Root) := V.seed w (X.payload z)

theorem seed_motion (p : GroupN N) (z w : Root) :
    left p (X.pair V z w) = V.seed w (X.moved p z) := by
  funext l
  simp only [left,pair,seed,payload,moved,acts,Finset.sum_mul,mul_assoc]

theorem horizontal {L : Fin N → R} (inside : X.Within L)
    (pos : ∀ i < r, X.sign i = .horizontal) (z w : Root) : Horizontal L (X.pair V z w) := by
  intro t a ha b hb
  have same := ((mem_run _ _ _).mp ha).trans ((mem_run _ _ _).mp hb).symm
  rcases inside a b same with e|⟨i,⟨j,rfl⟩,⟨l,rfl⟩⟩
  · rw [e,swap_self]
    exact left_one _
  rw [← Strip.Interval.embed_swap,seed_motion]
  apply congrArg (V.seed w)
  funext Y
  have h := congrFun (X.wave_action i (swap j l) z Y.1) Y.2
  rw [pos i.val i.isLt,Orientation.character,Complex.ofReal_one,one_smul] at h
  exact h

theorem pair_inner (same : X.D r = V.D q) (z w z' w' : Root) :
    (∑ l, conj (X.pair V z w l) * X.pair V z' w' l) =
      rootDot (X.D 0) z z' * rootDot (V.D 0) w w' := by
  rw [pair,pair,seed_inner]
  exact congrArg (· * rootDot (V.D 0) w w')
    (chain_inner (g := X.g) (F := X.D) (B := V.top) z z' X.valid same.symm)

section
variable (X : Series (n+k) r) (V : Series (n+k) q) (start : V.cut 0 = n)
  {L : Fin (n+k) → R} (inside : X.Within L)
  (pos : ∀ i < r, X.sign i = .horizontal) (neg : ∀ i < q, V.sign i = .vertical)

include inside pos neg in
theorem compressed_inner [Fintype R] [LinearOrder R] (inc : Monotone L)
    (same : X.D r = V.D q) (z w z' w' : Root) :
    let F := V.colors start
    (∑ T : F.Record L, ∑ l,
      conj (F.read L (X.pair V z w) T l) * F.read L (X.pair V z' w') T l) =
      rootDot (X.D 0) z z' * rootDot (V.D 0) w w' := by
  exact ((V.colors start).read_parseval L inc
    (X.horizontal V inside pos _ _) (X.horizontal V inside pos _ _)
    (V.alternating start neg _ _) (V.alternating start neg _ _)).trans
    (X.pair_inner V same z w z' w')

include inside pos neg in
theorem virtual_action [Fintype S] [LinearOrder S] {D : Fin (n+k) → S}
    (out : Monotone D) {P : Plan (n+k)} (G : Bands L P) (u : Reorder L D P.perm)
    (z w : Root) (T : (V.colors start).Record L) :
    let F := V.colors start
    F.read D (V.seed w (X.moved P.perm z)) (F.reindex u T) =
      ((-1 : ℂ) ^ F.parity G T) • left (F.activePlan G T).perm (F.read L (X.pair V z w) T) := by
  rw [← seed_motion]
  exact (V.colors start).table_action G T (X.horizontal V inside pos z w)
    (V.alternating start neg _ _) out u

end
end Fourier.Young.Cut.Panel.Series
