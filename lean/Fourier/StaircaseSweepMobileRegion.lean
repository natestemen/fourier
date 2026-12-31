import Fourier.StaircaseSweepRelist
import Fourier.StaircaseSweepPacket

/-!
# Signed sweep from Boolean programs and finite-list agreement

The premise for each meeting supplies only the programs, their
instruction limits and equations on the encoded labels. Equality of
the emitted lists across exterior controls is a separate obligation.
The final relabeling has the same basis-only specification.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.UnitGrid.Arbitrary
open BandKernel.Transport Young Strip CliffordT

variable {n b N p t r j k : ℕ} {s : Orientation} {f a : Frontier}
    {xs ds : List Cell} {R : Partition n}

def Supplied {W : Tile n} {ks : List Cell}
    (E : TapeMap n s (tape N p t b j k+r)) (order : ks.Perm (W.cells ++ W.rest))
    (A : W.Shapes) (d : Orientation) (fit : n ≤ b) (large : b ≤ 2*N)
    (K : Synthesis.Routine) (ht : t ≤ (N+1)^j) (u v h l e : ℕ) : Prop :=
  ∃ (T : Port.Lists.Format N p t b)
    (F : ∀ c : W.Segment s, Profile.Programs W (W.view c) A d (W.roots (W.view c)) fit large p t k)
    (J : ∀ c : W.Segment s, Journey
      (widen (reserve N p b j k (Port.Lists.count N p t b)) (Port.Lists.labels large K T))
      (W.mixed (W.view c) A d))
    (L : Layout (r := r) E order (sections K ht T F J)),
    (∀ i z, (sections K ht T F J).words i = (sections K ht T F J).words z) ∧
    L.enter.cost + L.leave.cost ≤ e ∧
    ∀ c, (F c).left.Counts u ∧ (F c).right.Counts v ∧
      (J c).Priced (h*step N p b) (l*step N p b)

/-- One precision slot per reserved letter and one per cell suffice
even after the two endpoint charges have been included. -/
def slots (ws : List Meeting) := (ws.map (fun w => w.letters+w.cells)).sum

theorem loss (N p t b : ℕ) (ws : List Meeting) :
    (ws.map (charge N p t b (beginError N p t b) (endError N p t b))).sum ≤
      (slots ws:ℝ) * tol (localBits N p t) := by
  induction ws with
  | nil => simp [slots]
  | cons w ws ih =>
    rw [List.map_cons,List.sum_cons,
      show slots (w::ws) = w.letters+w.cells+slots ws from List.sum_cons,
      Nat.cast_add,add_mul]
    apply add_le_add _ ih
    unfold charge beginError endError
    apply le_trans _ (Profile.slot_rate N p t w.letters w.cells)
    exact le_of_eq (by change _ = _ * tol (allocation N p t b).r; ring)

set_option maxHeartbeats 700000 in
theorem region (P : Plan R f ds a xs) (B : Shapes R) (d : Orientation)
    (E : TapeMap n s (tape N p t b j k+r)) (av : Reachable n a xs) (fv : Reachable n f ds)
    (fit : n ≤ b) (large : b ≤ 2*N) (K : Synthesis.Routine) (ht : t ≤ (N+1)^j)
    (u v h l e last : ℕ)
    (finish : ∀ {ks : List Cell} (reach : Reachable n f ks) (pe : ks.Perm ds),
      ∃ U : Update (tape N p t b j k+r), U.cost ≤ last ∧
        ∀ i, U.Maps (E.encode reach ((orderEquiv (grid s) f pe).symm i)) (E.encode fv i))
    (data : ∀ {ks : List Cell} (W : Tile n) (order : ks.Perm (W.cells ++ W.rest))
      (x : R.has false W.rows) (y : R.has true W.cols),
      let A := pairShapes B W x y
      W.meeting A d ∈ P.ledger B d →
      Supplied E order A d fit large K ht u v h l e) :
    ∃ U : Circuit (tape N p t b j k+r),
      U.length ≤ ((P.ledger B d).map (fun w => e + Packet.bill K N p b j k u v h l w)).sum + last ∧
      ∀ x : GroupN n → ℂ, WordSigned B d x →
        dist (eval U (E.placed av x)) (E.placed fv x) ≤
          (slots (P.ledger B d):ℝ) * tol (localBits N p t) * amplitudeNorm x := by
  refine (P.physical B d E av fv fit large (fits N p t b j k)
    (Profile.outside N p t b j k (Port.Lists.count N p t b))
    (beginError N p t b) (endError N p t b) (fun _ => mul_nonneg (by positivity) (tol_nonneg _))
    (fun _ => mul_nonneg (Nat.cast_nonneg _) (tol_nonneg _))
    (fun w => e + Packet.bill K N p b j k u v h l w) last ?_ ?_).imp (fun _ h => ⟨h.1,fun x ok =>
      (h.2 x ok).trans (mul_le_mul_of_nonneg_right (loss N p t b _) (Real.sqrt_nonneg _))⟩)
  · intro ks reach pe
    obtain ⟨U,le,ok⟩ := finish reach pe
    exact ⟨U.program,U.length.trans le,Mobile.relist E fv reach pe U ok⟩
  · intro ks W order x y A w used
    obtain ⟨T,F,J,L,same,outer,paid⟩ := data W order x y used
    apply Packet.registered (sections K ht T F J) same L outer
    intro c
    obtain ⟨left,right,route⟩ := paid c
    exact Packet.inner K ht T F J c left right route

end Fourier.Staircase.Sweep.Mobile
