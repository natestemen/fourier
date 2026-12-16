import Fourier.ReadingNorm
import Fourier.GridParallel

/-!
# Inner products at synchronized cuts

The individual saved files need not be normalized. Their squared
norms add to the full input norm, including the reference register.
The signed promise suffices for the grouped operation in the middle
of each round. Enter and leave preserve arbitrary amplitudes.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.UnitGrid.Chunks
open Young Layout Strip Geometry Arbitrary Carrier.Circuit Contents.Reading.Bank

variable {n b : ℕ} {k : Site b} {ks : List (Site b)} {s : Orientation}
    {C : Cuts n b} {R : Type} [Fintype R]

theorem action_ip {a : Frontier} {cs : List Cell} (s : Orientation) (av : Reachable n a cs)
    (i : Key b) : UnitaryAction (actions b s av i) :=
  (interval n i).anyCarrier_unitary (axis i) s av

def jointIP (v w : Joint C s R) :=
  ∑ d, ∑ r, ∑ m, ip (v d r m) (w d r m)

namespace Round
variable (a : Round n b k) (sch : Schedule b)

theorem enter_ip (v w : Joint a.src s R) :
    jointIP (a.enter v) (a.enter w) = jointIP v w := by
  refine Finset.sum_congr rfl fun d _ => Finset.sum_congr rfl fun r _ =>
    Finset.sum_congr rfl fun m _ => ?_
  let W := a.window d m
  exact Meeting.enter_ip (valid s W.reach) (action_ip s W.reach) (meeting W.task)
    W.file (v d r m) (w d r m)

theorem leave_ip (v w : Joint a.dst s R) :
    jointIP (a.leave v) (a.leave w) = jointIP v w := by
  refine Finset.sum_congr rfl fun d _ => Finset.sum_congr rfl fun r _ =>
    Finset.sum_congr rfl fun m _ => ?_
  let W := a.window d m
  exact Meeting.leave_ip (valid s W.finish) (action_ip s W.finish) (meeting W.task)
    W.file (v d r m) (w d r m)

theorem process_ip {v w : Joint a.src s R} (h : a.meets v) (g : a.meets w) :
    jointIP (a.process sch v) (a.process sch w) = jointIP v w := by
  refine Finset.sum_congr rfl fun d _ => Finset.sum_congr rfl fun r _ =>
    Finset.sum_congr rfl fun m _ => ?_
  let W := a.window d m
  simp only [process]
  rw [grouped_correct sch _ _ _ _ (h d r m),grouped_correct sch _ _ _ _ (g d r m)]
  exact transfer_unitary s W.reach W.legal.route (List.Perm.refl _) _ _

theorem run_ip {v w : Joint a.src s R} (h : a.meets (a.enter v)) (g : a.meets (a.enter w)) :
    jointIP (a.run sch v) (a.run sch w) = jointIP v w := by
  rw [run,run,a.leave_ip,a.process_ip sch h g,a.enter_ip]

end Round

theorem Program.eval_ip (sch : Schedule b) (t : Program n b C ks)
    {v w : Joint C s R} (h : t.safe sch v) (g : t.safe sch w) :
    jointIP (t.eval sch v) (t.eval sch w) = jointIP v w := by
  induction t with
  | done => rfl
  | next a t ih =>
    exact (ih h.2 g.2).trans (a.run_ip sch h.1 g.1)

theorem clearAll_ip (v w : Joint (endCuts n b) s R) :
    jointIP (clearAll v) (clearAll w) = jointIP v w := by
  refine Finset.sum_congr rfl fun d _ => Finset.sum_congr rfl fun r _ => ?_
  exact clear_ip (valid s (.of_ready (end_ready d.val))) (action_ip s (.of_ready (end_ready d.val))) b (keys b) (v d r) (w d r)

def changeCut (s : Orientation) (P : Position n) :=
  ((anyCut s (.start n)).symm.trans (anyCut s P.reach)).toLinearMap

theorem change_at (s : Orientation) (P : Position n) (v : GroupN n → ℂ) :
    changeCut s P (anyCut s (.start n) v) = anyCut s P.reach v := by
  simp only [changeCut,LinearEquiv.coe_coe,LinearEquiv.trans_apply,LinearEquiv.symm_apply_apply]

theorem change_across (s : Orientation) (P : Position n) (i : Key b) :
    Across (actions b s (.start n) i) (actions b s P.reach i) (changeCut s P) := by
  intro g v
  obtain ⟨u,rfl⟩ := (anyCut s (.start n)).surjective v
  rw [change_at,actions,actions,Slots.anyCarrier_at,Slots.anyCarrier_at,change_at]

theorem change_file (s : Orientation) (P : Position n) (v : GroupN n → ℂ) (m : Record n b) :
    branch s P.reach v m = changeCut s P (branch s (.start n) v m) := by
  have h := store_across b (valid s (.start n)) (change_across s P) (keys b)
    (anyCut s (.start n) v)
  rw [change_at] at h
  exact congrFun h m

theorem file_ip (s : Orientation) (P : Position n) (v w : GroupN n → ℂ) (m : Record n b) :
    ip (branch s P.reach v m) (branch s P.reach w m) =
      ip (branch s (.start n) v m) (branch s (.start n) w m) := by
  rw [change_file s P,change_file s P]
  obtain ⟨u,hu⟩ := (anyCut s (.start n)).surjective (branch s (.start n) v m)
  obtain ⟨z,hz⟩ := (anyCut s (.start n)).surjective (branch s (.start n) w m)
  rw [← hu,← hz,change_at,change_at]
  exact (anyCut_unitary s P.reach u z).trans (anyCut_unitary s (.start n) u z).symm

theorem waveAt_ip (C : Cuts n b) (s : Orientation) (x y : EuclideanSpace ℂ (Input n R)) :
    jointIP (waveAt C s x) (waveAt C s y) = ip (fun i => x i) (fun i => y i) := by
  unfold jointIP waveAt
  simp_rw [file_ip s (C _ _)]
  unfold ip
  rw [Fintype.sum_prod_type, Fintype.sum_sigma]
  refine Finset.sum_congr rfl fun d _ => ?_
  rw [Finset.sum_comm (s := Finset.univ (α := GroupN d.val))]
  refine Finset.sum_congr rfl fun r _ => ?_
  have h := store_ip (valid s (.start d.val)) (action_ip s (.start d.val)) b (keys b)
    (anyCut s (.start d.val) (sector x d r)) (anyCut s (.start d.val) (sector y d r))
  exact h.trans (anyCut_unitary s (.start d.val) (sector x d r) (sector y d r))

end Fourier.RectangleSchedule.UnitGrid.Chunks
