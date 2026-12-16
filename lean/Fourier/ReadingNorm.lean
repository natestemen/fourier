import Fourier.CarrierNorm
import Fourier.ReadingEncounter

/-!
# Carrier changes on the saved file and on both active bands

Split one file coordinate from its spectators. Its update is the
unitary carrier shift on that fiber, even if all memory entries are
entangled with the table. Slab changes preserve inner products for
every file separately.
-/

noncomputable section
open scoped Classical
namespace Fourier.Contents.Reading
open Carrier.Circuit Young

variable {X I : Type} [Fintype X] {n b : ℕ} {D : Action n X}

theorem local_ip (A : Shape n) (h : UnitaryAction D) (p : Tag b) :
    UnitaryAction (localAction A D p) :=
  fun g => h ((carrier A b p.1 p.2).embed g)

theorem send_ip (A : Shape n) (law : Law D) (h : UnitaryAction D) (d e : Profile b)
    (ps : List (Tag b)) (v w : X → ℂ) :
    ip (send A D d e ps v) (send A D d e ps w) = ip v w := by
  induction ps generalizing d v w with
  | nil => rfl
  | cons p ps ih =>
    rw [send,LinearMap.comp_apply,LinearMap.comp_apply,ih]
    exact swapIndex_ip (local_law A law p) (local_ip A h p) _ v w

theorem back_ip (A : Shape n) (law : Law D) (h : UnitaryAction D) (d e : Profile b)
    (ps : List (Tag b)) (v w : X → ℂ) :
    ip (back A D d e ps v) (back A D d e ps w) = ip v w := by
  induction ps generalizing d v w with
  | nil => rfl
  | cons p ps ih =>
    rw [back,LinearMap.comp_apply,LinearMap.comp_apply,reset,swapIndex_ip (local_law A law p)
      (local_ip A h p),ih]

namespace Bank
variable {k : I → ℕ} {F : Family k X}

theorem Request.enter_ip (a : Request I b) (law : Law (F a.id)) (h : UnitaryAction (F a.id))
    (m : MemoryFile k) (v w : X → ℂ) : ip (a.enter F m v) (a.enter F m w) = ip v w := by
  unfold enter
  cases m a.id with
  | none => rfl
  | some z => rw [start]; exact send_ip z.1 law h (initialProfile b) (fun _ => a.sign) (bandTags a.band) v w

theorem Request.leave_ip (a : Request I b) (law : Law (F a.id)) (h : UnitaryAction (F a.id))
    (m : MemoryFile k) (v w : X → ℂ) : ip (a.leave F m v) (a.leave F m w) = ip v w := by
  unfold leave
  cases m a.id with
  | none => rfl
  | some z => rw [finish]; exact back_ip z.1 law h (initialProfile b) (fun _ => a.sign) (bandTags a.band) v w

variable (law : ∀ i, Law (F i)) (h : ∀ i, UnitaryAction (F i))

include law h in
theorem Meeting.enter_ip (a : Meeting I b) (m : MemoryFile k) (v w : X → ℂ) :
    ip (a.enter F m v) (a.enter F m w) = ip v w := by
  rw [enter,LinearMap.comp_apply,LinearMap.comp_apply,a.right.enter_ip (law _) (h _),
    a.left.enter_ip (law _) (h _)]

include law h in
theorem Meeting.leave_ip (a : Meeting I b) (m : MemoryFile k) (v w : X → ℂ) :
    ip (a.leave F m v) (a.leave F m w) = ip v w := by
  rw [leave,LinearMap.comp_apply,LinearMap.comp_apply,a.left.leave_ip (law _) (h _),
    a.right.leave_ip (law _) (h _)]

variable [Fintype I] [Fintype (MemoryFile k)]

theorem access_ip (b : ℕ) (i : I) (ok : Law (F i)) (u : UnitaryAction (F i))
    (v w : MemoryFile k → X → ℂ) :
    pairIP (access b F i v) (access b F i w) = pairIP v w := by
  let e := Equiv.piSplitAt i (fun j => Memory (k j))
  unfold pairIP
  rw [← Equiv.sum_comp e.symm,← Equiv.sum_comp e.symm (fun m => ip (v m) (w m)),
    Fintype.sum_prod_type_right,Fintype.sum_prod_type_right]
  refine Finset.sum_congr rfl fun r _ => ?_
  let m := e.symm (none,r)
  have upd (a : Memory (k i)) : e.symm (a,r) = Function.update m i a := by
    apply e.injective
    rw [Equiv.apply_symm_apply]
    apply Prod.ext
    · exact (Function.update_self i a m).symm
    · funext j
      change r j = Function.update m i a j.val
      rw [Function.update_of_ne j.property]
      exact (congrFun (congrArg Prod.snd (e.apply_symm_apply (none,r))) j).symm
  simp_rw [upd]
  have hh := shift_ip ok u (Carrier.save (fun A => index A b))
    (fun a => v (Function.update m i a)) (fun a => w (Function.update m i a))
  rw [← slice_access,← slice_access] at hh
  exact hh

include law h in
theorem store_ip (b : ℕ) (ids : List I) (v w : X → ℂ) :
    pairIP (store b F ids v) (store b F ids w) = ip v w := by
  induction ids with
  | nil => exact put_ip (blank k) v w
  | cons i ids ih =>
    rw [store, LinearMap.comp_apply, LinearMap.comp_apply, access_ip b i (law i) (h i), ih]

include law h in
theorem clear_ip (b : ℕ) (ids : List I) (v w : MemoryFile k → X → ℂ) :
    pairIP (clear b F ids v) (clear b F ids w) = pairIP v w := by
  induction ids generalizing v w with
  | nil => rfl
  | cons i ids ih =>
    rw [clear,LinearMap.comp_apply,LinearMap.comp_apply,ih,access_ip b i (law i) (h i)]

end Bank
end Fourier.Contents.Reading
