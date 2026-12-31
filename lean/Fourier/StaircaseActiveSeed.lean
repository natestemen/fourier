import Fourier.StaircaseActiveHardware

/-!
# Public tie geometry of a seeded virtual exchange

The two open walks share the same tag and row count, even though the
adjacent real words can have different lengths and can be empty.
Each endpoint coordinate is a spectator of both walks.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
open Contents Young Young.Cut.Panel RectangleSchedule RectangleSchedule.Geometry
open RectangleSchedule.UnitGrid.Slice Primary Carrier.Circuit

variable {a n k m b q x : ℕ} {g : Geometry}

def coordinates (p : Primary.Port g a q m n k) (f : Young.Label m → ℂ) :=
  Wave.read (endProfile (g := g) (r := a) (q := q)) (moveLabel p.total.symm f)

theorem emit_coordinates (p : Primary.Port g a q m n k)
    (f : g.Ends × g.OpenInput a q → ℂ) :
    coordinates p (p.emit f) = onEnds p.signs f := by
  obtain ⟨s,rfl,rfl,rfl,_⟩ := p
  exact end_orthonormal.extract _

theorem read_coordinates (p : Primary.Port g a q m n k)
    (f : Young.Label m → ℂ) : onEnds p.signs (p.read f) = coordinates p f :=
  (onEnds p.signs).apply_symm_apply _

structure Seed (m b q x : ℕ) where
  n : ℕ
  k : ℕ
  V : Series (n+k) q
  start : V.cut 0 = n
  neg : ∀ i < q, V.sign i = .vertical
  bound : n+k ≤ m
  B : Shape (n+k)
  P : Plan (n+k)
  inside : Within x b P
  last : P.c = n+k
  D : YoungDiagram
  rank : D.card = P.a
  xs : List ℕ
  ys : List ℕ
  left : xs.sum = P.x
  right : ys.sum = P.y
  low : xs.length ≤ Exchange.slots b m
  high : ys.length ≤ Exchange.slots b m
  edge : Fill D × Fill (V.D 0)

namespace Seed
variable (S : Seed m b q x)

def src := port S.V S.start S.D (S.xs ++ S.ys)
  (total_size S.P S.last S.rank S.left S.right)

def dst := swap_port S.D S.xs S.ys S.V S.start
  (total_swapped S.P S.last S.rank S.left S.right)

def tie : Tie m (Exchange.slots b m) q where
  count := (S.xs ++ S.ys).length
  source := View.of_port S.src S.bound _ _ S.low S.high List.length_append.symm
  target := View.of_port S.dst S.bound _ _ S.high S.low (by simp [Nat.add_comm])
  plan := bandsPlan S.xs S.ys
  first := rfl
  last := rfl
  split := rfl
  start := rfl
  stop := rfl
  left := rfl
  right := rfl

abbrev Amplitudes := Tableau S.B → ℂ

def packed (f : S.Amplitudes) := Primary.pack S.V S.B (anchor (S.V.D 0)) f

def read (f : S.Amplitudes) (j : S.tie.Start) := S.src.read (S.packed f) (S.edge,j)

def enter (f : S.Amplitudes) (j : S.tie.source.Finish) :=
  coordinates S.src (S.packed f) (S.edge,j)

def leave (f : S.Amplitudes) (j : S.tie.target.Finish) :=
  coordinates S.dst (S.packed (young S.B S.P.perm f)) (S.edge,j)

theorem read_exact (f : S.Amplitudes) :
    rectangle S.tie.source.signs (S.read f) = S.enter f :=
  funext fun j => congrFun (read_coordinates S.src (S.packed f)) (S.edge,j)

def Valid (f : S.Amplitudes) : Prop :=
  (∃ T : Fill S.D, Based T f) ∧
    Primary.Chain (young S.B) .horizontal f S.P.a (S.xs ++ S.ys) S.P.c

theorem emit_exact (hx : x ≤ b) (big : M ≤ b) {f : S.Amplitudes} (h : S.Valid f) :
    rectangle S.tie.target.signs (S.tie.center b x (S.read f)) = S.leave f := by
  obtain ⟨⟨T,base⟩,signed⟩ := h
  have cap := (Compressed.side_cap hx S.inside).trans (chunk_cover big)
  have e := (Compressed.seeded_eq S.V S.start S.B S.P S.last S.rank S.left S.right
    hx big S.inside S.low S.high f).trans
      (seed_returns S.V S.start S.B S.P S.last S.rank S.left S.right S.neg rfl cap T base signed)
  apply funext
  intro j
  have eq := congrArg (coordinates S.dst) e
  unfold Compressed.seeded at eq
  rw [emit_coordinates] at eq
  exact congrFun eq (S.edge,j)

end Seed
end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
