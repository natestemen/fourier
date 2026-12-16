import Fourier.PanelExchange

/-!
# The transported labels are the destination strip intervals

Any destination chain with the reordered lengths has precisely the
predicted run labels. This holds independently of its internal shapes
and includes a fixed old prefix with singleton labels.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut.Panel
open Finset Equiv

private theorem labels_unique {N m : ℕ} {L M : Fin N → Fin m} (a : Monotone L) (b : Monotone M)
    (e : ∀ i, (run L i).card = (run M i).card) : L = M := by
  have aux {X Y : Fin N → Fin m} (hx : Monotone X) (hy : Monotone Y)
      (same : ∀ i, (run X i).card = (run Y i).card) (t : Fin N) : Y t ≤ X t := by
    by_contra! lt
    let D := Iic (X t)
    have sub : Iic t ⊆ univ.filter (fun i => X i ∈ D) :=
      fun _ h => mem_filter.mpr ⟨mem_univ _,mem_Iic.mpr (hx (mem_Iic.mp h))⟩
    have low : univ.filter (fun i => Y i ∈ D) ⊆ Iio t := by
      intro i hi
      exact mem_Iio.mpr (lt_of_not_ge fun le => lt.not_ge
        ((hy le).trans (mem_Iic.mp (mem_filter.mp hi).2)))
    have eq : (univ.filter (fun i => X i ∈ D)).card =
        (univ.filter (fun i => Y i ∈ D)).card := by
      rw [← sum_card_fiberwise_eq_card_filter univ D X,← sum_card_fiberwise_eq_card_filter univ D Y]
      have aux (A : Fin N → Fin m) (i : Fin m) :
          univ.filter (fun t => A t = i) = run A i := by
        ext
        simp [mem_run]
      apply sum_congr rfl
      intro i _
      rw [aux,aux,same]
    have bad := (card_le_card sub).trans (eq.le.trans (card_le_card low))
    rw [Fin.card_Iic,Fin.card_Iio] at bad
    omega
  exact funext fun t => le_antisymm (aux b a (fun i => (e i).symm) t) (aux a b e t)

namespace Series
variable {N r : ℕ} (X Y : Series N r) (Z : Plan r)

theorem singleton (i : Fin (X.cut 0)) : (run X.labels (i.castAdd r)).card = 1 := by
  let t : Fin N := ⟨i.val,i.isLt.trans_le ((X.mono (Nat.zero_le r) le_rfl).trans_eq X.final)⟩
  rw [show run X.labels (i.castAdd r) = {t} from ?_,card_singleton]
  ext j
  rw [mem_run,mem_singleton]
  constructor
  · intro h
    have e := (X.threshold 0 (Nat.zero_le _) j).mp (by
      rw [h,Fin.val_castAdd,Nat.add_zero]; exact i.isLt)
    apply Fin.ext
    simpa only [labels,dif_pos e,Fin.val_castAdd,t] using congrArg Fin.val h
  · rintro rfl
    have h : t.val < X.cut 0 := i.isLt
    rw [labels,dif_pos h]
    rfl

def samePrefix (e : X.cut 0 = Y.cut 0) :=
  finCongr (show X.cut 0 + r = Y.cut 0 + r by rw [e])

theorem destination (e : X.cut 0 = Y.cut 0)
    (lengths : ∀ i : Fin r, Y.amount (Z.perm i).val = X.amount i.val) :
    X.samePrefix Y e ∘ X.transported Z = Y.labels := by
  have inc : Monotone (X.samePrefix Y e ∘ X.transported Z) :=
    fun _ _ le => X.ordered_output Z le
  refine labels_unique inc Y.labels_mono ?_
  intro u
  obtain ⟨v,rfl⟩ := (X.samePrefix Y e).surjective u
  obtain ⟨t,rfl⟩ := (X.order Z).names.surjective v
  have eq : run (X.samePrefix Y e ∘ X.transported Z) (X.samePrefix Y e ((X.order Z).names t)) =
      run (X.transported Z) ((X.order Z).names t) := by
    ext i
    rw [mem_run,mem_run,Function.comp_apply,(X.samePrefix Y e).injective.eq_iff]
  have slots : run (X.transported Z) ((X.order Z).names t) =
      (run X.labels t).image (X.physical Z).perm := (X.order Z).slots t
  rw [eq,slots,card_image_of_injective _ (X.physical Z).perm.injective]
  cases t using Fin.addCases with
  | left i =>
    have cast : X.samePrefix Y e (i.castAdd r) = (i.cast e).castAdd r := Fin.ext rfl
    rw [X.names_prefix,cast,X.singleton,Y.singleton]
  | right i =>
    have cast (j : Fin r) : X.samePrefix Y e (j.natAdd (X.cut 0)) = j.natAdd (Y.cut 0) :=
      Fin.ext (show X.cut 0 + j.val = Y.cut 0 + j.val by rw [e])
    rw [X.names_run,cast,X.run_size,Y.run_size,lengths]

theorem destination_within (e : X.cut 0 = Y.cut 0)
    (lengths : ∀ i : Fin r, Y.amount (Z.perm i).val = X.amount i.val) :
    Y.Within (X.transported Z) := by
  intro a b eq
  apply Y.labels_within a b
  rw [← X.destination Y Z e lengths]
  exact congrArg (X.samePrefix Y e) eq

end Series
end Fourier.Young.Cut.Panel
