import Fourier.FmmTree

/-!
# Amplitude recurrence in the sparse sampler

The proof treats a completely empty tree explicitly, not just zero
children. In that case every target remains at zero on the clean input.
-/

noncomputable section
namespace Fourier.Fmm.Tree
open Real CliffordT
variable {n m : ℕ} {Z : Type*} [Fintype Z] (T : Tree n m Z)

def ready (r : ℕ) (x : Bits n) := ∀ j : Fin m, j.val < r → x (T.wire j) = false
instance (r : ℕ) (x : Bits n) : Decidable (T.ready r x) := by unfold ready; infer_instance

omit [Fintype Z] in
theorem ready_next (i : Fin m) (x : Bits n) :
    T.ready (i.val+1) x ↔ T.ready i.val x ∧ x (T.wire i) = false := by
  constructor
  · exact fun h => ⟨fun j hj => h j (by omega),h i (by omega)⟩
  · rintro ⟨h,e⟩ j hj
    by_cases u : j = i
    · exact u ▸ e
    · exact h j (by omega)

omit [Fintype Z] in
theorem ready_flip (i : Fin m) (x : Bits n) :
    T.ready i.val (flip (T.wire i) x) ↔ T.ready i.val x := by
  have e (j : Fin m) (h : j.val < i.val) :
      flip (T.wire i) x (T.wire j) = x (T.wire j) :=
    flip_other (T.wire.injective.ne (by omega)) _
  exact ⟨fun h j hj => (e j hj).symm.trans (h j hj),fun h j hj => (e j hj).trans (h j hj)⟩

def initial (x : Bits n) : ℝ := if T.ready m x then 1 else 0

def amplitude (r : ℕ) (x : Bits n) :=
  if T.mass m x = 0 then T.initial x else
    if T.ready r x then √(T.mass r x) / √(T.mass m x) else 0

theorem start (x : Bits n) : T.amplitude m x = T.initial x := by
  rw [amplitude]
  split
  · rfl
  · next h =>
    have e := lt_of_le_of_ne (T.mass_nonneg m x) (Ne.symm h)
    rw [div_self (sqrt_pos.mpr e).ne',initial]

theorem finish (x : Bits n) (z : Z) (e : x ∘ T.wire = T.label z) :
    T.amplitude 0 x = Packet.sample (T.weight x) z + Packet.miss (T.weight x) * T.initial x := by
  rw [amplitude,leaf T x z e,root,Packet.sample,Packet.miss]
  have r : T.ready 0 x := fun j h => by omega
  rw [if_pos r,sqrt_sq (T.nonneg x z)]
  split <;> simp_all

theorem outside (x : Bits n) (e : ∀ z, x ∘ T.wire ≠ T.label z) :
    T.amplitude 0 x = Packet.miss (T.weight x) * T.initial x := by
  rw [amplitude,absent T x e,root,Packet.miss]
  split <;> simp_all

theorem before (i : Fin m) (x : Bits n) (hp : T.mass m x ≠ 0) (h : T.ready i.val x) :
    T.amplitude (i.val+1) x = if x (T.wire i) then 0
      else √(T.mass (i.val+1) x) / √(T.mass m x) := by
  cases e : x (T.wire i) <;> simp [amplitude,hp,ready_next,e,h]

theorem after (i : Fin m) (x : Bits n) (hp : T.mass m x ≠ 0) (h : T.ready i.val x) :
    T.amplitude i.val x =
      (if x (T.wire i) then sin (T.theta i x) else cos (T.theta i x)) *
        (√(T.mass (i.val+1) x) / √(T.mass m x)) := by
  rw [amplitude,if_neg hp,if_pos h,← mul_div_assoc,T.step]

theorem telescope (i : Fin m) (x : Bits n) (z : ℂ) :
    (cos (T.theta i x):ℂ) * ((T.amplitude (i.val+1) x:ℂ)*z) +
      (sin (T.theta i x):ℂ) *
        (if x (T.wire i) then (T.amplitude (i.val+1) (flip (T.wire i) x):ℂ)*z
          else -((T.amplitude (i.val+1) (flip (T.wire i) x):ℂ)*z)) =
      (T.amplitude i.val x:ℂ)*z := by
  by_cases hp : T.mass m x = 0
  · simp [theta_empty T i x hp,amplitude,hp]
  have hf : T.mass m (flip (T.wire i) x) ≠ 0 := by rw [T.root_flip]; exact hp
  by_cases h : T.ready i.val x
  · have h' := (T.ready_flip i x).mpr h
    rw [T.after i x hp h,T.before i x hp h,T.before i _ hf h',T.parent_flip,
      T.root_flip,flip_self]
    cases x (T.wire i) <;> simp [mul_assoc]
  · have h' := mt (T.ready_flip i x).mp h
    have hn := mt (T.ready_next i x).mp (by simp [h])
    have hn' := mt (T.ready_next i (flip (T.wire i) x)).mp (by simp [h'])
    simp [amplitude,h,hp,hf,hn,hn']

end Fourier.Fmm.Tree
