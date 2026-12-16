import Fourier.PanelRestore
import Fourier.OpenEndpoints

/-!
# The virtual panel initialized by the inverse open rectangle

Both signed series are read from a genuine final seam. The physical
state from the inverse rectangle agrees on every deletion mask with
the reversed signed seed. Compressing it, moving the hit table and
active registers, and completing the suffix restores exactly the
original virtual chain.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut.Panel.Colors

variable {n k : ℕ} {ι R : Type}

def compress (F : Colors n k ι) (L : Fin (n+k) → R) (x : Space n k) (T : F.Record L) :=
  (F.weight L T : ℂ) • x (F.chooseMask L T)

end Fourier.Young.Cut.Panel.Colors

namespace Fourier.RectangleSchedule.Geometry.Seam
open Contents Young Young.Cut.Panel Edge

variable {g : Geometry} {r q : ℕ} (x : g.Seam r q q)

abbrev total (g : Geometry) (q : ℕ) := g.rank 0 + g.rest q 0

def imageSeries : Series (total g q) r where
  g := g
  D i := x.shape (r-i+q)
  valid _ h := x.rows_valid h
  finish := by simpa only [Nat.sub_self,Nat.zero_add] using x.rank_eq.trans (g.rank_rest (Nat.zero_le q))

def virtualSeries : Series (total g q) q where
  g := g.byColumn
  D := x.shape
  valid _ h := (x.completed h).1
  finish := x.rank_eq.trans (g.rank_rest (Nat.zero_le q))

theorem virtual_start : x.virtualSeries.cut 0 = g.rank 0 := congrArg YoungDiagram.card x.start

def pendingColors := x.virtualSeries.colors x.virtual_start

theorem same_endpoint : x.imageSeries.D r = x.virtualSeries.D q := by
  simp [imageSeries,virtualSeries]

theorem pair_eq (z w : Root) :
    x.imageSeries.pair x.virtualSeries z w = fun l => rootedSeam x z w l := by
  funext l
  simp only [Series.pair,Series.seed,Series.payload,Series.wave,chainAmp,
    imageSeries,virtualSeries,rootedSeam,rooted,colWave,x.start]

variable (signs : g.Opposite r q) (z w : Root)

def inverseState : g.Physical q 0 :=
  openStart signs z w ((rectangle signs).symm (Pi.single (g.lastSeam r q x) 1))

private theorem reversed {m n k : ℕ} (e : n = m+k) (v : Young.Cut.Space m k)
    (f : {l : ℕ} → Label l → ℂ)
    (ok : ∀ t : Label n, Young.Cut.sweepAt e v t = f t) :
    v = Young.Cut.reverse m k f := by
  subst n
  rw [← show Young.Cut.suffix m k v = f from funext ok,Young.Cut.reverse_suffix]

theorem inverse_eq :
    x.inverseState signs z w =
      Young.Cut.reverse (g.rank 0) (g.rest q 0) (x.imageSeries.pair x.virtualSeries z w) := by
  rw [pair_eq]
  apply reversed (g.rank_rest (Nat.zero_le q)) _ (fun {_} l => rootedSeam x z w l)
  intro t
  rw [inverseState,open_rectangle,LinearEquiv.apply_symm_apply]
  simp [Pi.single_apply,openFinish]

theorem from_open {R S : Type} [Fintype S] [LinearOrder S]
    {L : Fin (total g q) → R} {D : Fin (total g q) → S}
    (inside : x.imageSeries.Within L) (out : Monotone D)
    (pos : ∀ i < r, g.sign (row i) = .horizontal)
    (neg : ∀ j < q, g.sign (col j) = .vertical)
    {P : Plan (total g q)} (G : Bands L P) (u : Reorder L D P.perm) :
    let F := x.pendingColors
    Young.Cut.suffix (g.rank 0) (g.rest q 0)
      (F.write D (F.central G u (F.compress L (x.inverseState signs z w)))) =
      x.virtualSeries.seed w (x.imageSeries.moved P.perm z) := by
  rw [x.inverse_eq]
  exact x.imageSeries.restored x.virtualSeries x.virtual_start inside pos neg out G u z w

end Fourier.RectangleSchedule.Geometry.Seam
